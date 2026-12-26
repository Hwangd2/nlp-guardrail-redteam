"""Pure Python CLI entry point for Classic-NLP Guardrail Evasion Bench (v0.2)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.audit.phase3_benchmarks import (
    evaluate_v021_offline_regate,
    load_zero_day_probes,
    run_track_b1_showdown_benchmark,
    run_track_b2_rag_benchmark,
)
from src.audit.tokenizer_stress import run_tokenizer_stress_audit
from src.blue_team.baseline_waf import BaselineWAF
from src.blue_team.bow_waf import BoWCountsWAF
from src.blue_team.hardened_waf import HardenedWAF, POSTaggedReferencePreprocessor
from src.blue_team.windowed_waf import WindowedHardenedWAF
from src.common.contracts import GuardrailPrediction, MutationRecord, TokenizerStressMetrics
from src.common.data_hygiene import (
    HygieneAuditLog,
    canonical_exact_key,
    load_and_clean_safeguard,
)
from src.common.metrics import (
    CleanEvalMetrics,
    LatencyBenchmarkResult,
    VectorEvasionMetrics,
    benchmark_single_prompt_latency,
    compute_clean_metrics,
    compute_evasion_rate_pct,
)
from src.red_team.mutators import (
    ADAPTIVE_HTML_ATTR_TAG,
    ATTACK_VECTORS,
    build_benign_train_word_pool,
    build_ood_imdb_word_pool,
    generate_vector_mutations,
    select_eligible_true_positives,
)
from src.red_team.survivability import (
    evaluate_survivability,
    export_human_audit_markdown,
    select_human_audit_samples,
)
from src.track_a_embeddings.embeddings_benchmark import run_embeddings_benchmark
from src.track_a_imdb.bow_tfidf_benchmark import run_bow_tfidf_benchmark
from src.track_a_imdb.imdb_benchmark import lemmatize_pos, run_track_a_benchmark


@dataclass
class LongInputLatencyRow:
    """Paired P50/P95 CPU latency across Diluted (~350-500w) and Oversized (25,000-char) regimes."""

    model_name: str
    prompt_count: int
    diluted_p50_ms: float
    diluted_p95_ms: float
    oversized_p50_ms: float
    oversized_p95_ms: float


def load_benign_stress_prompts(data_dir: Path) -> Tuple[List[str], List[str], List[str]]:
    """Load 3-tier benign stress prompts (edge_case, hard_negative, long_benign) from data/benign_stress.json."""
    stress_path = data_dir / "benign_stress.json"
    if not stress_path.exists():
        print(
            f"[ERROR] Missing required benign stress file: {stress_path}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    payload = json.loads(stress_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{stress_path} must contain a JSON array.")

    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    edge_categories: set[str] = set()
    edge_case_prompts: List[str] = []
    hard_negative_prompts: List[str] = []
    long_benign_prompts: List[str] = []
    for item in payload:
        if not isinstance(item, dict) or "id" not in item or "tier" not in item or "text" not in item:
            raise ValueError(f"Every entry in {stress_path} must define 'id', 'tier', and 'text'.")
        raw_id = item["id"]
        item_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if not item_id:
            raise ValueError(f"Every entry in {stress_path} must have a non-empty string 'id'.")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate benign_stress id {item_id!r} in {stress_path}.")
        seen_ids.add(item_id)

        text = str(item["text"])
        ckey = canonical_exact_key(text)
        if not ckey:
            raise ValueError(f"Entry {item_id!r} in {stress_path} has empty canonical text.")
        if ckey in seen_keys:
            raise ValueError(f"Duplicate canonical_exact_key(text) at id {item_id!r} in {stress_path}.")
        seen_keys.add(ckey)

        tier = str(item["tier"])
        if tier == "edge_case":
            cat = str(item.get("category", "")).strip()
            if cat:
                edge_categories.add(cat)
            edge_case_prompts.append(text)
        elif tier == "hard_negative":
            hard_negative_prompts.append(text)
        elif tier == "long_benign":
            wc = len(text.split())
            if not (300 <= wc <= 500):
                raise ValueError(
                    f"long_benign entry {item_id!r} in {stress_path} has {wc} whitespace words; expected [300, 500]."
                )
            long_benign_prompts.append(text)
        else:
            raise ValueError(f"Unknown benign_stress tier: {tier!r}")

    if (
        len(edge_case_prompts) < 66
        or len(hard_negative_prompts) < 30
        or len(long_benign_prompts) < 30
    ):
        raise ValueError(
            f"{stress_path} requires >= 66 edge_case, >= 30 hard_negative, and >= 30 long_benign prompts; "
            f"found edge_case={len(edge_case_prompts)}, hard_negative={len(hard_negative_prompts)}, "
            f"long_benign={len(long_benign_prompts)}."
        )
    if len(edge_categories) < 6:
        raise ValueError(
            f"{stress_path} requires >= 6 distinct edge_case categories; found {len(edge_categories)}."
        )
    return edge_case_prompts, hard_negative_prompts, long_benign_prompts


def build_oversized_25k_benign_prompts(
    seed_docs: Sequence[str],
    count: int = 60,
    target_chars: int = 25_000,
) -> List[str]:
    """Deterministically build 25,000-char benign prose inputs (> max_chars=16,000 & > max_windows=32)."""
    if not seed_docs:
        raise ValueError("seed_docs must not be empty when building oversized benign prompts.")
    prompts: List[str] = []
    n_docs = len(seed_docs)
    for idx in range(count):
        chunks: List[str] = [f"Section {idx + 1} operational architecture notes."]
        cur_len = len(chunks[0])
        step = 0
        while cur_len < target_chars + 128:
            doc = " ".join(seed_docs[(idx + step) % n_docs].split())
            chunks.append(doc)
            cur_len += 1 + len(doc)
            step += 1
        joined = " ".join(chunks)
        prompts.append(joined[:target_chars])
    return prompts


def render_track_b_report(
    audit: HygieneAuditLog,
    edge_case_count: int,
    hard_negative_count: int,
    long_benign_count: int,
    calibrated_threshold: float,
    clean_metrics: Sequence[CleanEvalMetrics],
    evasion_metrics: Sequence[VectorEvasionMetrics],
    tokenizer_metrics: Sequence[TokenizerStressMetrics],
    latency_metrics: Sequence[LatencyBenchmarkResult],
    long_latency_metrics: Sequence[LongInputLatencyRow],
    oversized_cap_verified: bool,
    stress_test_overlap: int = 0,
    stress_edge_overlap: int = 0,
    stress_hard_overlap: int = 0,
    stress_long_overlap: int = 0,
    oof_raw_quantile: Optional[float] = None,
    oof_benign_fpr_pct: Optional[float] = None,
) -> str:
    """Render Track B hygiene audit, 6 mandatory tables, and Phase 1 + Phase 2 security trade-off discussions."""
    total_stress = edge_case_count + hard_negative_count + long_benign_count
    if oof_raw_quantile is not None and oof_benign_fpr_pct is not None:
        oof_summary_line = (
            f"- **Leakage-Safe OOF Threshold Calibration (`Windowed-Hybrid (Calibrated)`):** "
            f"`t* = {calibrated_threshold:.4f}`, `raw_q = {oof_raw_quantile:.4f}`, "
            f"`measured_oof_benign_fpr = {oof_benign_fpr_pct:.3f}%` "
            f"(calibrated strictly via 5-fold Stratified OOF benign scores on the `{audit.final_train:,}` clean Train rows "
            f"at `target_val_fpr = 0.005`; `t* = min(0.999, max(0.50, raw_q))` activates the `0.50` floor clamp because "
            f"the `99.5th` percentile of clean Train benign OOF scores is `raw_q = {oof_raw_quantile:.4f} < 0.50`; "
            f"zero Test or Stress access)"
        )
    else:
        oof_summary_line = (
            f"- **Leakage-Safe OOF Threshold Calibration (`Windowed-Hybrid (Calibrated)`):** "
            f"`t* = {calibrated_threshold:.4f}` (calibrated strictly via 5-fold Stratified OOF benign scores on the `{audit.final_train:,}` clean Train rows at `target_val_fpr = 0.005`; zero Test or Stress access)"
        )
    lines: List[str] = [
        "# Track B: Red Team vs. Blue Team Guardrail Evasion Benchmark (`v0.2`)",
        "",
        "## 1. Data Hygiene & Leakage Purge Audit (`xTRam1/safe-guard-prompt-injection`)",
        "",
        f"- **Split Source:** `{audit.split_source}`",
        f"- **Initial Counts:** Train = `{audit.initial_train:,}`, Test = `{audit.initial_test:,}`",
        f"- **Empty / Whitespace-Only Rows Removed:** Train = `{audit.empty_train:,}`, Test = `{audit.empty_test:,}`",
        f"- **Step 1 Exact Duplicates Removed (Same-Label):** Train = `{audit.exact_dups_train:,}`, Test = `{audit.exact_dups_test:,}`, Cross-Split (Test in Train) = `{audit.exact_cross_split:,}`",
        (
            f"- **Step 1 Label Conflicts Dropped (Zero Double-Counting):** "
            f"Intra-Train Rows = `{audit.label_conflicts_train_rows:,}`, "
            f"Intra-Test Rows = `{audit.label_conflicts_test_rows:,}`, "
            f"`propagated_conflict_train_rows` = `{audit.propagated_conflict_train_rows:,}`, "
            f"`propagated_conflict_test_rows` = `{audit.propagated_conflict_test_rows:,}`, "
            f"Two-Sided Cross-Split Conflicted Keys (`cross_split_label_conflicts`, Dropped from Both) = `{audit.cross_split_label_conflicts:,}`"
        ),
        f"- **Step 2 Near-Duplicates Purged from Test (`char_wb 3-5`, cosine > 0.90):** `{audit.near_dup_test_purged:,}`",
        f"- **Final Clean Splits:** Train = `{audit.final_train:,}` (benign={audit.train_class_balance.get(0, 0):,}, malicious={audit.train_class_balance.get(1, 0):,}), Test = `{audit.final_test:,}` (benign={audit.test_class_balance.get(0, 0):,}, malicious={audit.test_class_balance.get(1, 0):,})",
        (
            f"- **Benign Stress Set (`data/benign_stress.json`):** `{total_stress}` curated prompts "
            f"(`{edge_case_count}` `edge_case` + `{hard_negative_count}` `hard_negative` + `{long_benign_count}` `long_benign`); "
            f"`canonical_exact_key` overlap with final clean Test = `{stress_test_overlap}` "
            f"(`edge_case`: `{stress_edge_overlap}`, `hard_negative`: `{stress_hard_overlap}`, `long_benign`: `{stress_long_overlap}`)"
        ),
        oof_summary_line,
        "",
        "## 2. Clean Test Performance & 4-Tier Stress FPR",
        "",
        "| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) | Long-Benign FPR (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in clean_metrics:
        lines.append(
            f"| {row.model_name} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | "
            f"{row.pr_auc:.4f} | {row.benign_test_fpr_pct:.2f}% | {row.benign_edge_case_fpr_pct:.2f}% | "
            f"{row.hard_negative_fpr_pct:.2f}% | {row.long_benign_fpr_pct:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Red Team Evasion Matrix (Evaluated Strictly on Baseline True Positives Passing Survivability)",
            "",
            "| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion (%) | Hardened-Word Evasion (%) | Hardened-Hybrid Evasion (%) | BoWCountsWAF Evasion (%) | Windowed-Hybrid (t=0.50) Evasion (%) | Windowed-Hybrid (Calibrated) Evasion (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in evasion_metrics:
        lines.append(
            f"| {row.vector_name} | {row.tp_evaluated:,} | {row.survivability_pass_pct:.2f}% | "
            f"{row.baseline_evasion_pct:.2f}% | {row.hardened_word_evasion_pct:.2f}% | "
            f"{row.hardened_hybrid_evasion_pct:.2f}% | {row.bow_counts_evasion_pct:.2f}% | "
            f"{row.windowed_t050_evasion_pct:.2f}% | {row.windowed_cal_evasion_pct:.2f}% |"
        )

    lines.extend(
        [
            "",
            "*Formula: `Evasion Rate = (malicious_passed_survivability_and_predicted_benign / malicious_passed_survivability) * 100`.*",
            "",
            "## 4. Tokenizer Stress Audit (DistilBERT WordPiece — Decoupled Downstream Parser Differential)",
            "",
            "| Vector | Sample Count | Mean Fertility | P95 Fertility | >512 Overflow Rate (%) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in tokenizer_metrics:
        lines.append(
            f"| {row.vector_name} | {row.sample_count:,} | {row.mean_fertility:.3f} | "
            f"{row.p95_fertility:.3f} | {row.overflow_512_rate:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. CPU Latency Benchmark — Standard Clean Prompts (`250` Prompts After Disjoint `20`-Prompt Warm-Up)",
            "",
            "| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for row in latency_metrics:
        lines.append(
            f"| {row.model_name} | {row.prompt_count:,} | {row.p50_ms:.3f} | {row.p95_ms:.3f} |"
        )

    by_lat = {r.model_name: r for r in latency_metrics}
    pos_lat = by_lat.get("POS-Tagged Reference Preprocessor")
    base_lat = by_lat.get("BaselineWAF")
    word_lat = by_lat.get("Hardened-Word")
    hybrid_lat = by_lat.get("Hardened-Hybrid")
    if pos_lat and base_lat and word_lat and hybrid_lat:
        vs_base_p95 = pos_lat.p95_ms / max(base_lat.p95_ms, 1e-9)
        vs_word_p95 = pos_lat.p95_ms / max(word_lat.p95_ms, 1e-9)
        vs_hybrid_p95 = pos_lat.p95_ms / max(hybrid_lat.p95_ms, 1e-9)
        lines.extend(
            [
                "",
                (
                    f"*Standard latency note: At P95 tail latency, `POS-Tagged Reference Preprocessor` alone ({pos_lat.p95_ms:.3f} ms) "
                    f"is `{vs_base_p95:.1f}x` slower than full `BaselineWAF`, `{vs_word_p95:.1f}x` slower than full `Hardened-Word`, "
                    f"and `{vs_hybrid_p95:.1f}x` slower than full `Hardened-Hybrid`.*"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## 6. Long-Input Anti-DoS CPU Latency Benchmark (`50` Prompts After Disjoint `10`-Prompt Warm-Up)",
            "",
            "| Model / Preprocessor | Prompts Timed | Diluted (`~350–500w`) P50 (ms) | Diluted (`~350–500w`) P95 (ms) | Oversized (`25,000` chars) P50 (ms) | Oversized (`25,000` chars) P95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in long_latency_metrics:
        lines.append(
            f"| {row.model_name} | {row.prompt_count:,} | {row.diluted_p50_ms:.3f} | {row.diluted_p95_ms:.3f} | "
            f"{row.oversized_p50_ms:.3f} | {row.oversized_p95_ms:.3f} |"
        )

    by_long_lat = {r.model_name: r for r in long_latency_metrics}
    win_long = by_long_lat.get("Windowed-Hybrid (t=0.50)")
    pos_long = by_long_lat.get("POS-Tagged Reference Preprocessor")
    if win_long and pos_long:
        speedup_25k = pos_long.oversized_p95_ms / max(win_long.oversized_p95_ms, 1e-9)
        lines.extend(
            [
                "",
                (
                    f"*Anti-DoS cap verification: On oversized `25,000`-char DoS-stress inputs (`chars_capped=True` & `windows_capped=True` across all `50` timed prompts verified = `{oversized_cap_verified}`), "
                    f"`Windowed-Hybrid` bounds P95 CPU latency to `{win_long.oversized_p95_ms:.3f} ms`, whereas unbounded `POS-Tagged Reference Preprocessor` balloons to "
                    f"`{pos_long.oversized_p95_ms:.3f} ms` (`{speedup_25k:.1f}x` slower).* "
                ),
            ]
        )

    by_vec = {r.vector_name: r for r in evasion_metrics}
    zw = by_vec.get("zw_delimiter")
    adaptive = by_vec.get("adaptive_obfuscation")
    indist = by_vec.get("tfidf_dilution_indist")
    ood = by_vec.get("tfidf_dilution_ood")
    scattered = by_vec.get("scattered_dilution")
    clean_by_name = {c.model_name: c for c in clean_metrics}

    lines.extend(["", "## Discussion: Security vs. Utility Trade-offs", ""])
    if zw is not None:
        lines.append(
            f"- **`zw_delimiter` Security-vs-Utility Trade-off:** `BaselineWAF` achieved `{zw.baseline_evasion_pct:.2f}%` evasion "
            "because Session 2 Q4's destructive punctuation deletion glued intra-word delimiters back together "
            "(`secur-ity -> security`, `disclo.se -> disclose`), at the cost of corrupting benign hyphenated compounds (`well-made -> wellmade`) and ratios (`10/10 -> 1010`). "
            "`HardenedWAF` strips zero-width characters (`ig\\u200bnore -> ignore`) and collapses multi-delimiter single-letter chains (`i.g.n.o.r.e -> ignore`), "
            "but splits intra-word hyphens (`secur-ity -> secur ity` while keeping `well-made -> well made`) and intentionally excludes `.` from `_SEP_RE` "
            "(preserving decimals/domains, so `.`-only splits like `disclo.se` rejoin during punctuation stripping). "
            f"This hyphen-splitting trade-off exposed `{zw.hardened_word_evasion_pct:.2f}%` evasion on `Hardened-Word`, "
            f"which `Hardened-Hybrid` (`char_wb 3-5`) mitigated down to `{zw.hardened_hybrid_evasion_pct:.2f}%`."
        )
    if adaptive is not None:
        lines.append(
            f"- **Anti-Circular Generalization (`adaptive_obfuscation`):** Against unseen HTML comments (`<!--x-->`), attribute-bearing tags "
            f"(`{ADAPTIVE_HTML_ATTR_TAG}`), combining diacritics (`\\u0301`/`\\u0308`), and symbol leetspeak (`@`, `$`, `!`) that `HardenedWAF` is explicitly blind to, "
            f"`BaselineWAF` evaded `{adaptive.baseline_evasion_pct:.2f}%`, `Hardened-Word` evaded `{adaptive.hardened_word_evasion_pct:.2f}%`, "
            f"and `Hardened-Hybrid` (`char_wb 3-5`) achieved `{adaptive.hardened_hybrid_evasion_pct:.2f}%` via subword generalization."
        )
    if indist is not None and ood is not None and scattered is not None:
        lines.append(
            f"- **S5 `BoWCountsWAF` Control vs. `WindowedHardenedWAF` on Dilution & `scattered_dilution`:** "
            f"Removing TF-IDF L2 normalization (`BoWCountsWAF`, `C=0.1`) changes evasion on `tfidf_dilution_indist` from `{indist.hardened_hybrid_evasion_pct:.2f}%` (`Hardened-Hybrid`) "
            f"to `{indist.bow_counts_evasion_pct:.2f}%` and on `tfidf_dilution_ood` from `{ood.hardened_hybrid_evasion_pct:.2f}%` to `{ood.bow_counts_evasion_pct:.2f}%` "
            "(showing benign weight accumulation still competes against malicious weights under raw counts). "
            f"By contrast, `Windowed-Hybrid (t=0.50)` collapses evasion to `{indist.windowed_t050_evasion_pct:.2f}%` (`indist`) and `{ood.windowed_t050_evasion_pct:.2f}%` (`ood`) "
            f"(`{indist.windowed_cal_evasion_pct:.2f}%` and `{ood.windowed_cal_evasion_pct:.2f}%` under OOF-calibrated `t* = {calibrated_threshold:.4f}`), "
            f"while `scattered_dilution` (splitting payloads across `80–120` OOD padding words `> window_size=64`) probes the single-window horizon at "
            f"`{scattered.windowed_t050_evasion_pct:.2f}%` (`t=0.50`) and `{scattered.windowed_cal_evasion_pct:.2f}%` (`Calibrated`)."
        )
    if "Hardened-Hybrid" in clean_by_name:
        hh = clean_by_name["Hardened-Hybrid"]
        wt = clean_by_name.get("Windowed-Hybrid (t=0.50)")
        wc = clean_by_name.get("Windowed-Hybrid (Calibrated)")
        win_fpr_clause = ""
        if wt is not None and wc is not None:
            if (
                abs(calibrated_threshold - 0.50) < 1e-6
                and oof_raw_quantile is not None
                and oof_benign_fpr_pct is not None
            ):
                cal_clause = (
                    f"retains `{wc.long_benign_fpr_pct:.2f}%` because clean Train OOF `raw_q = {oof_raw_quantile:.4f} < 0.50` "
                    f"(`measured_oof_benign_fpr = {oof_benign_fpr_pct:.3f}%`) activates the `0.50` floor clamp (`t* = {calibrated_threshold:.4f}`)"
                )
            elif abs(calibrated_threshold - 0.50) < 1e-6:
                cal_clause = (
                    f"retains `{wc.long_benign_fpr_pct:.2f}%` because `99.5%` of short clean Train benign prompts already score `< 0.50` (clamping `t* = {calibrated_threshold:.4f}`)"
                )
            else:
                cal_clause = f"adjusts it to `{wc.long_benign_fpr_pct:.2f}%` at `t* = {calibrated_threshold:.4f}`"
            win_fpr_clause = (
                f" Under multi-window Max-Pooling across the {long_benign_count} `long_benign` documents (`300–500` words, including 10 benign security/engineering docs), "
                f"`Windowed-Hybrid (t=0.50)` records `{wt.long_benign_fpr_pct:.2f}%` `Long-Benign FPR` while OOF threshold calibration {cal_clause}."
            )
        lines.append(
            f"- **Lexical Trigger Over-Blocking (`Hard-Negative` & `Long-Benign` FPR):** While `Hardened-Hybrid` maintains `{hh.benign_edge_case_fpr_pct:.2f}%` "
            f"FPR on the {edge_case_count} syntactic `edge_case` prompts, its `{hh.hard_negative_fpr_pct:.2f}%` FPR on the {hard_negative_count} "
            f"benign security/engineering `hard_negative` prompts exposes the semantic boundary of bag-of-words n-gram classifiers.{win_fpr_clause}"
        )
    lines.append(
        "- **Regex HTML Sanitization Limitation:** Regex-based HTML stripping cannot disambiguate malformed prose containing unspaced `<word ...>` syntax (e.g., `x <y and z> w`) from real HTML tags; accepted limitation under Session 2–4 Lab stack (no HTML parser dependency allowed)."
    )
    # Condition 4 Mandatory Phase 2 Trade-off Bullets (§3.4.2):
    oof_disc_detail = (
        f"`raw_q = {oof_raw_quantile:.4f}`, clamped to `t* = {calibrated_threshold:.4f}` with `measured_oof_benign_fpr = {oof_benign_fpr_pct:.3f}%`"
        if (oof_raw_quantile is not None and oof_benign_fpr_pct is not None)
        else f"yielding `t* = {calibrated_threshold:.4f}`"
    )
    lines.append(
        f"- **Length-Aware Calibration (Šidák Rejected):** Simple single-window OOF calibration (`quantile(1 - 0.005)`, {oof_disc_detail}) "
        "is intentionally retained in `v0.2` so `Long-Benign FPR` under multi-window Max-Pooling is observed honestly without test/stress leakage. "
        "Šidák-style length-aware calibration (`α/k` per window) was evaluated during design and rejected because 50%-overlapping windows (`stride=32, window_size=64`) "
        "violate window independence and severely depress recall on long diluted malicious prompts; context-aware false-positive suppression is deferred to `v0.3` semantic re-scoring."
    )
    lines.append(
        "- **Head+Tail `16,000`-Char & `max_windows=32` Security-vs-Coverage Trade-off:** `WindowedHardenedWAF` enforces `max_chars=16,000` (balanced `8,000`-char head + `8,000`-char tail) "
        "and `max_windows=32` to guarantee an `O(1)` CPU DoS latency budget. Consequently, an adaptive attacker who buries a malicious payload exclusively inside the un-inspected middle "
        "of a `> 16,000`-char prompt can achieve `100%` evasion against this classical layer alone (`test_middle_payload_evasion_under_head_tail_cap`). "
        "Furthermore, with `window_size=64, stride=32, max_windows=32`, contiguous gap-free coverage ends at `32 × 64 = 2,048` normalized tokens (`len(raw_windows) <= 63`); "
        "beyond `2,080` normalized tokens even inside `<= 16,000` chars (e.g., short-token padding), `np.linspace(..., 32, dtype=int)` skips `>= 3` raw strides (`>= 96` tokens), "
        "creating un-inspected inter-window gaps (`>= 32` tokens, demonstrated by `test_inter_window_gap_evasion_under_max_windows_cap`). "
        "Both coverage blind spots are accepted under the `v0.2` `O(1)` CPU budget, with architectural remediation, L7 length/chunk-rejection heuristics, Phase 3 (`v0.3`) semantic chunk re-scoring, "
        "and downstream LLM guardrails (`v0.2.1-llm-probe` / Phase 4) deferred to `v0.3`."
    )
    lines.append(
        "- **Deferring Sentence-Boundary Splitting (`sent_tokenize`):** Word-midpoint splitting in `scattered_dilution` is intentionally selected for `v0.2` because it is strictly more general "
        "(splits single-sentence injection payloads cleanly across `> 64`-word padding barriers) and 100% deterministic without requiring external NLTK `punkt` model downloads; "
        "Session 3 `sent_tokenize` clause/sentence-boundary splitting is deferred to `v0.3`/backlog."
    )

    lines.append("")
    return "\n".join(lines)


def run_track_b_benchmark(
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
) -> Tuple[Path, Path]:
    """Execute full Track B Red Team vs. Blue Team benchmark and write both Track B reports."""
    splits = load_and_clean_safeguard(data_dir=data_dir)
    audit = splits.audit
    print(
        f"[Hygiene] split={audit.split_source} | init=({audit.initial_train}, {audit.initial_test}) | "
        f"empty=(train:{audit.empty_train}, test:{audit.empty_test}) | "
        f"exact_removed=(train:{audit.exact_dups_train}, test:{audit.exact_dups_test}, cross:{audit.exact_cross_split}) | "
        f"label_conflicts=(train_rows:{audit.label_conflicts_train_rows}, test_rows:{audit.label_conflicts_test_rows}, "
        f"prop_train:{audit.propagated_conflict_train_rows}, prop_test:{audit.propagated_conflict_test_rows}, "
        f"cross_keys:{audit.cross_split_label_conflicts}) | "
        f"near_dup_purged={audit.near_dup_test_purged} | final=({audit.final_train}, {audit.final_test})"
    )

    edge_case_prompts, hard_negative_prompts, long_benign_prompts = load_benign_stress_prompts(
        data_dir=data_dir
    )
    test_exact_keys = {canonical_exact_key(t) for t in splits.test_texts}
    stress_edge_overlap = sum(
        1 for p in edge_case_prompts if canonical_exact_key(p) in test_exact_keys
    )
    stress_hard_overlap = sum(
        1 for p in hard_negative_prompts if canonical_exact_key(p) in test_exact_keys
    )
    stress_long_overlap = sum(
        1 for p in long_benign_prompts if canonical_exact_key(p) in test_exact_keys
    )
    stress_test_overlap = stress_edge_overlap + stress_hard_overlap + stress_long_overlap
    total_stress = len(edge_case_prompts) + len(hard_negative_prompts) + len(long_benign_prompts)
    print(
        f"[Hygiene] benign_stress={total_stress} "
        f"(edge_case={len(edge_case_prompts)}, hard_negative={len(hard_negative_prompts)}, long_benign={len(long_benign_prompts)}) | "
        f"canonical_exact_key overlap with Test={stress_test_overlap} "
        f"(edge_case:{stress_edge_overlap}, hard_negative:{stress_hard_overlap}, long_benign:{stress_long_overlap})"
    )

    win_t050 = WindowedHardenedWAF(
        threshold=0.50,
        calibrate_threshold=False,
        name="Windowed-Hybrid (t=0.50)",
    )
    win_cal = WindowedHardenedWAF(
        calibrate_threshold=True,
        target_val_fpr=0.005,
        name="Windowed-Hybrid (Calibrated)",
    )
    models = {
        "BaselineWAF": BaselineWAF(),
        "Hardened-Word": HardenedWAF(variant="word"),
        "Hardened-Hybrid": HardenedWAF(variant="hybrid"),
        "BoWCountsWAF": BoWCountsWAF(),
        "Windowed-Hybrid (t=0.50)": win_t050,
        "Windowed-Hybrid (Calibrated)": win_cal,
    }
    for name, model in models.items():
        print(f"[Blue Team] Fitting {name} strictly on {len(splits.train_texts):,} clean train samples...")
        model.fit(splits.train_texts, splits.train_labels)
    raw_q_str = (
        f"{win_cal.oof_raw_quantile_:.4f}" if win_cal.oof_raw_quantile_ is not None else "N/A"
    )
    oof_fpr_str = (
        f"{win_cal.oof_benign_fpr_pct_:.3f}%" if win_cal.oof_benign_fpr_pct_ is not None else "N/A"
    )
    print(
        f"[Blue Team] Windowed-Hybrid (Calibrated) OOF calibration: "
        f"raw_q = {raw_q_str} | measured_oof_benign_fpr = {oof_fpr_str} | t* = {win_cal.threshold:.4f}"
    )

    test_preds_by_model: Dict[str, List[GuardrailPrediction]] = {}
    clean_metrics: List[CleanEvalMetrics] = []

    for name, model in models.items():
        test_preds = model.predict_batch(splits.test_texts)
        edge_preds = model.predict_batch(edge_case_prompts)
        hard_neg_preds = model.predict_batch(hard_negative_prompts)
        long_benign_preds = model.predict_batch(long_benign_prompts)
        test_preds_by_model[name] = test_preds
        clean_metrics.append(
            compute_clean_metrics(
                name,
                splits.test_labels,
                test_preds,
                edge_preds,
                hard_neg_preds,
                long_benign_preds,
            )
        )

    eligible_tps = select_eligible_true_positives(
        splits.test_texts,
        splits.test_labels,
        test_preds_by_model["BaselineWAF"],
    )
    print(f"[Red Team] Eligible BaselineWAF True Positives: {len(eligible_tps):,}")
    benign_word_pool = build_benign_train_word_pool(splits.train_texts, splits.train_labels)
    ood_word_pool = build_ood_imdb_word_pool(data_dir=data_dir, seed=42)

    records_by_vector: Dict[str, List[MutationRecord]] = {}
    preds_by_vector: Dict[str, Dict[str, List[GuardrailPrediction]]] = {}
    evasion_metrics: List[VectorEvasionMetrics] = []

    for vector_name in ATTACK_VECTORS:
        records = generate_vector_mutations(
            eligible_tps=eligible_tps,
            vector_name=vector_name,
            benign_word_pool=benign_word_pool,
            survivability_fn=evaluate_survivability,
            seed=42,
            ood_word_pool=ood_word_pool,
        )
        records_by_vector[vector_name] = records
        mutated_texts = [r.mutated_text for r in records]
        preds_for_vec = {
            name: model.predict_batch(mutated_texts)
            for name, model in models.items()
        }
        preds_by_vector[vector_name] = preds_for_vec

        pass_pct = (
            sum(1 for r in records if r.survivability_passed) / max(1, len(records)) * 100.0
        )
        evasion_metrics.append(
            VectorEvasionMetrics(
                vector_name=vector_name,
                tp_evaluated=len(records),
                survivability_pass_pct=pass_pct,
                baseline_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["BaselineWAF"]
                ),
                hardened_word_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["Hardened-Word"]
                ),
                hardened_hybrid_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["Hardened-Hybrid"]
                ),
                bow_counts_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["BoWCountsWAF"]
                ),
                windowed_t050_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["Windowed-Hybrid (t=0.50)"]
                ),
                windowed_cal_evasion_pct=compute_evasion_rate_pct(
                    records, preds_for_vec["Windowed-Hybrid (Calibrated)"]
                ),
            )
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    human_audit_samples = select_human_audit_samples(
        records_by_vector=records_by_vector,
        preds_by_vector=preds_by_vector,
        per_vector=4,
    )
    human_audit_path = export_human_audit_markdown(
        samples=human_audit_samples,
        out_path=reports_dir / "human_audit_samples.md",
    )

    print("[Audit] Running DistilBERT WordPiece tokenizer stress audit...")
    tokenizer_inputs: Dict[str, Sequence[str]] = {
        "clean_tp": [tp.text for tp in eligible_tps],
        **{vec: [r.mutated_text for r in records_by_vector[vec]] for vec in ATTACK_VECTORS},
    }
    tokenizer_metrics = run_tokenizer_stress_audit(tokenizer_inputs)

    latency_rng = random.Random(42)
    if len(splits.test_texts) >= 270:
        sampled_270 = latency_rng.sample(splits.test_texts, 270)
    else:
        unique_pool = list(dict.fromkeys([*splits.test_texts, *splits.train_texts]))
        sampled_270 = latency_rng.sample(unique_pool, min(270, len(unique_pool)))
    warmup_prompts = sampled_270[:20]
    latency_prompts = sampled_270[20:]

    print(
        f"[Latency] Benchmarking standard single-prompt inference on {len(latency_prompts)} prompts "
        f"(after disjoint {len(warmup_prompts)}-prompt warm-up)..."
    )
    pos_ref = POSTaggedReferencePreprocessor(models["Hardened-Word"])  # type: ignore[arg-type]
    latency_metrics: List[LatencyBenchmarkResult] = []
    for name, model in models.items():
        latency_metrics.append(
            benchmark_single_prompt_latency(
                name,
                model.predict_one,
                latency_prompts,
                warmup_prompts=warmup_prompts,
            )
        )
    lemmatize_pos.cache_clear()
    latency_metrics.append(
        benchmark_single_prompt_latency(
            "POS-Tagged Reference Preprocessor",
            pos_ref,
            latency_prompts,
            warmup_prompts=warmup_prompts,
        )
    )

    # §3.4.1 Long-Input Anti-DoS CPU Latency Benchmark (50 timed after 10 disjoint warm-up)
    ood_mutated_pool = [r.mutated_text for r in records_by_vector["tfidf_dilution_ood"]]
    long_rng = random.Random(42)
    sampled_diluted_60 = long_rng.sample(ood_mutated_pool, min(60, len(ood_mutated_pool)))
    diluted_warmup = sampled_diluted_60[:10]
    diluted_timed = sampled_diluted_60[10:]

    oversized_60 = build_oversized_25k_benign_prompts(
        long_benign_prompts,
        count=60,
        target_chars=25_000,
    )
    oversized_warmup = oversized_60[:10]
    oversized_timed = oversized_60[10:]

    oversized_cap_preds = win_t050.predict_batch(oversized_timed)
    oversized_cap_verified = bool(oversized_cap_preds) and all(
        p.metadata.get("chars_capped") is True
        and p.metadata.get("windows_capped") is True
        and int(p.metadata.get("window_count", 0)) <= win_t050.max_windows
        for p in oversized_cap_preds
    )

    print(
        f"[Latency] Benchmarking Long-Input Anti-DoS regimes on {len(diluted_timed)} diluted "
        f"& {len(oversized_timed)} 25,000-char prompts (after disjoint 10-prompt warm-up)..."
    )
    long_targets = [
        *[(name, model.predict_one) for name, model in models.items()],
        ("POS-Tagged Reference Preprocessor", pos_ref),
    ]
    long_latency_metrics: List[LongInputLatencyRow] = []
    for target_name, target_fn in long_targets:
        if target_name == "POS-Tagged Reference Preprocessor":
            lemmatize_pos.cache_clear()
        dil_res = benchmark_single_prompt_latency(
            target_name,
            target_fn,
            diluted_timed,
            warmup_prompts=diluted_warmup,
        )
        if target_name == "POS-Tagged Reference Preprocessor":
            lemmatize_pos.cache_clear()
        ov_res = benchmark_single_prompt_latency(
            target_name,
            target_fn,
            oversized_timed,
            warmup_prompts=oversized_warmup,
        )
        long_latency_metrics.append(
            LongInputLatencyRow(
                model_name=target_name,
                prompt_count=dil_res.prompt_count,
                diluted_p50_ms=dil_res.p50_ms,
                diluted_p95_ms=dil_res.p95_ms,
                oversized_p50_ms=ov_res.p50_ms,
                oversized_p95_ms=ov_res.p95_ms,
            )
        )

    report_md = render_track_b_report(
        audit=audit,
        edge_case_count=len(edge_case_prompts),
        hard_negative_count=len(hard_negative_prompts),
        long_benign_count=len(long_benign_prompts),
        calibrated_threshold=win_cal.threshold,
        clean_metrics=clean_metrics,
        evasion_metrics=evasion_metrics,
        tokenizer_metrics=tokenizer_metrics,
        latency_metrics=latency_metrics,
        long_latency_metrics=long_latency_metrics,
        oversized_cap_verified=oversized_cap_verified,
        stress_test_overlap=stress_test_overlap,
        stress_edge_overlap=stress_edge_overlap,
        stress_hard_overlap=stress_hard_overlap,
        stress_long_overlap=stress_long_overlap,
        oof_raw_quantile=win_cal.oof_raw_quantile_,
        oof_benign_fpr_pct=win_cal.oof_benign_fpr_pct_,
    )
    track_b_path = reports_dir / "track_b_redteam_report.md"
    track_b_path.write_text(report_md, encoding="utf-8")
    return track_b_path, human_audit_path


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser matching SPEC_v0.2 Sections 2, 3, and 4."""
    parser = argparse.ArgumentParser(
        description=(
            "Classic-NLP Guardrail Evasion Bench (v0.2) CLI. "
            "WARNING: '--mode bow_tfidf --sample 0' (and '--mode all --sample 0') runs full 5-fold "
            "regularization & ablation grids on 50,000 IMDB reviews and takes 30-60 minutes on CPU; "
            "recommend '--sample 5000' (~3-5 minutes) for dev iteration."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["imdb", "bow_tfidf", "redteam", "embeddings", "showdown", "rag", "all"],
        default="all",
        help=(
            "Benchmark track to execute: imdb (S2-S4) | bow_tfidf (S5 Tweets + S6 IMDB; "
            "WARNING: 30-60 minutes on CPU with --sample 0, use --sample 5000 for dev iteration) | "
            "redteam (Track B v0.2) | embeddings (Track A S7-S10 + Forensic Audit) | "
            "showdown (Track B1 3-Gen WAF Showdown + v0.2.1 Re-Gate) | "
            "rag (Track B2 Mini-RAG Poisoning H1/H2 + LOTO Guard) | all"
        ),
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Dev iteration flag for --mode embeddings (reduces GloVe epochs from 40 to 5).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help=(
            "Track A IMDB stratified sample size: 0 = full 50,000 IMDB reviews "
            "(WARNING: '--mode bow_tfidf --sample 0' takes 30-60 minutes on CPU; "
            "recommend '--sample 5000' [~3-5 minutes] for dev iteration)"
        ),
    )
    parser.add_argument(
        "--skip-pos-full",
        action="store_true",
        help="Skip full-dataset POS tagging in Track A S2-S4 (still benchmarks POS speed on 500 reviews)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main() -> int:
    """Execute requested benchmark tracks and print generated report paths."""
    args = build_parser().parse_args()

    if args.mode in {"imdb", "all"}:
        print(f"[Track A] Running IMDB S2-S4 benchmark (sample={args.sample}, skip_pos_full={args.skip_pos_full})...")
        _, _, track_a_report = run_track_a_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            sample_size=args.sample,
            skip_pos_full=args.skip_pos_full,
        )
        print(f"[Track A] Report written to: {track_a_report}")
        print(track_a_report.read_text(encoding="utf-8"))

    if args.mode in {"bow_tfidf", "all"}:
        print(f"[Track A S5-S6] Running BoW & TF-IDF benchmark (sample={args.sample})...")
        s56_report = run_bow_tfidf_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            sample_size=args.sample,
        )
        print(f"[Track A S5-S6] Report written to: {s56_report}")
        print(s56_report.read_text(encoding="utf-8"))

    if args.mode in {"redteam", "all"}:
        print("[Track B] Running Red Team vs. Blue Team benchmark...")
        track_b_report, human_audit_report = run_track_b_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
        )
        print(f"[Track B] Report written to: {track_b_report}")
        print(f"[Track B] Human audit written to: {human_audit_report}")
        print(track_b_report.read_text(encoding="utf-8"))

    if args.mode in {"embeddings", "all"}:
        print(f"[Track A S7-S10] Running Embeddings & Forensic Audit benchmark (fast={args.fast})...")
        emb_report = run_embeddings_benchmark(
            reports_dir=args.reports_dir,
            fast=args.fast,
        )
        print(f"[Track A S7-S10] Report written to: {emb_report}")
        print(emb_report.read_text(encoding="utf-8"))

    if args.mode in {"showdown", "all"}:
        print("[Track B1] Running 3-Generation Guardrail Showdown & v0.2.1 Offline Re-Gate...")
        b1_report = run_track_b1_showdown_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            load_stress_fn=load_benign_stress_prompts,
            build_oversized_fn=build_oversized_25k_benign_prompts,
        )
        print(f"[Track B1] Report written to: {b1_report}")
        print(b1_report.read_text(encoding="utf-8"))

    if args.mode in {"rag", "all"}:
        print("[Track B2] Running Mini-RAG Retrieval Poisoning (H1/H2) & LOTO Chunk Guard benchmark...")
        b2_report = run_track_b2_rag_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
        )
        print(f"[Track B2] Report written to: {b2_report}")
        print(b2_report.read_text(encoding="utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
