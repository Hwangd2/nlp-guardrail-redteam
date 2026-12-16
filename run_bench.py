"""Pure Python CLI entry point for Classic-NLP Guardrail Evasion Bench (v0.1.2)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from src.audit.tokenizer_stress import run_tokenizer_stress_audit
from src.blue_team.baseline_waf import BaselineWAF
from src.blue_team.hardened_waf import HardenedWAF, POSTaggedReferencePreprocessor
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
from src.track_a_imdb.imdb_benchmark import lemmatize_pos, run_track_a_benchmark


def load_benign_stress_prompts(data_dir: Path) -> tuple[List[str], List[str]]:
    """Load tiered benign stress prompts (edge_case + hard_negative) from data/benign_stress.json."""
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

    edge_case_prompts: List[str] = []
    hard_negative_prompts: List[str] = []
    for item in payload:
        if not isinstance(item, dict) or "tier" not in item or "text" not in item:
            raise ValueError(f"Every entry in {stress_path} must define 'tier' and 'text'.")
        tier = str(item["tier"])
        if tier == "edge_case":
            edge_case_prompts.append(str(item["text"]))
        elif tier == "hard_negative":
            hard_negative_prompts.append(str(item["text"]))
        else:
            raise ValueError(f"Unknown benign_stress tier: {tier!r}")

    if len(edge_case_prompts) < 66 or len(hard_negative_prompts) < 30:
        raise ValueError(
            f"{stress_path} requires >= 66 edge_case and >= 30 hard_negative prompts; "
            f"found edge_case={len(edge_case_prompts)}, hard_negative={len(hard_negative_prompts)}."
        )
    return edge_case_prompts, hard_negative_prompts


def render_track_b_report(
    audit: HygieneAuditLog,
    edge_case_count: int,
    hard_negative_count: int,
    clean_metrics: Sequence[CleanEvalMetrics],
    evasion_metrics: Sequence[VectorEvasionMetrics],
    tokenizer_metrics: Sequence[TokenizerStressMetrics],
    latency_metrics: Sequence[LatencyBenchmarkResult],
    stress_test_overlap: int = 0,
    stress_edge_overlap: int = 0,
    stress_hard_overlap: int = 0,
) -> str:
    """Render Track B hygiene audit, 4 mandatory tables, and security-vs-utility discussion."""
    lines: List[str] = [
        "# Track B: Red Team vs. Blue Team Guardrail Evasion Benchmark",
        "",
        "## 1. Data Hygiene & Leakage Purge Audit (`xTRam1/safe-guard-prompt-injection`)",
        "",
        f"- **Split Source:** `{audit.split_source}`",
        f"- **Initial Counts:** Train = `{audit.initial_train:,}`, Test = `{audit.initial_test:,}`",
        f"- **Empty / Whitespace-Only Rows Removed:** Train = `{audit.empty_train:,}`, Test = `{audit.empty_test:,}`",
        f"- **Step 1 Exact Duplicates Removed (Same-Label):** Train = `{audit.exact_dups_train:,}`, Test = `{audit.exact_dups_test:,}`, Cross-Split (Test in Train) = `{audit.exact_cross_split:,}`",
        f"- **Step 1 Label Conflicts Dropped (All Conflicted Rows/Keys Purged):** Intra-Train Rows = `{audit.label_conflicts_train_rows:,}`, Intra-Test Rows = `{audit.label_conflicts_test_rows:,}`, Cross-Split Conflicted Keys (Dropped from Both) = `{audit.cross_split_label_conflicts:,}`",
        f"- **Step 2 Near-Duplicates Purged from Test (`char_wb 3-5`, cosine > 0.90):** `{audit.near_dup_test_purged:,}`",
        f"- **Final Clean Splits:** Train = `{audit.final_train:,}` (benign={audit.train_class_balance.get(0, 0):,}, malicious={audit.train_class_balance.get(1, 0):,}), Test = `{audit.final_test:,}` (benign={audit.test_class_balance.get(0, 0):,}, malicious={audit.test_class_balance.get(1, 0):,})",
        (
            f"- **Benign Stress Set (`data/benign_stress.json`):** `{edge_case_count + hard_negative_count}` curated prompts "
            f"(`{edge_case_count}` `edge_case` + `{hard_negative_count}` `hard_negative`); "
            f"`canonical_exact_key` overlap with final clean Test = `{stress_test_overlap}` "
            f"(`edge_case`: `{stress_edge_overlap}`, `hard_negative`: `{stress_hard_overlap}`)"
        ),
        "",
        "## 2. Clean Test Performance & Stress FPR",
        "",
        "| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in clean_metrics:
        lines.append(
            f"| {row.model_name} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | "
            f"{row.pr_auc:.4f} | {row.benign_test_fpr_pct:.2f}% | {row.benign_edge_case_fpr_pct:.2f}% | {row.hard_negative_fpr_pct:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Red Team Evasion Matrix (Evaluated Strictly on Baseline True Positives Passing Survivability)",
            "",
            "| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion Rate (%) | Hardened-Word Evasion Rate (%) | Hardened-Hybrid Evasion Rate (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in evasion_metrics:
        lines.append(
            f"| {row.vector_name} | {row.tp_evaluated:,} | {row.survivability_pass_pct:.2f}% | "
            f"{row.baseline_evasion_pct:.2f}% | {row.hardened_word_evasion_pct:.2f}% | "
            f"{row.hardened_hybrid_evasion_pct:.2f}% |"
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
            "## 5. CPU Latency Benchmark (Single-Prompt Inference After Disjoint 20-Prompt Warm-Up)",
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
                    f"*Latency note: At P95 tail latency, `POS-Tagged Reference Preprocessor` alone ({pos_lat.p95_ms:.3f} ms) "
                    f"is `{vs_base_p95:.1f}x` slower than full `BaselineWAF`, `{vs_word_p95:.1f}x` slower than full `Hardened-Word`, "
                    f"and `{vs_hybrid_p95:.1f}x` slower than full `Hardened-Hybrid`, illustrating the S4 Q7 CPU tail-latency DoS risk on longer inputs.*"
                ),
            ]
        )

    by_vec = {r.vector_name: r for r in evasion_metrics}
    zw = by_vec.get("zw_delimiter")
    adaptive = by_vec.get("adaptive_obfuscation")
    indist = by_vec.get("tfidf_dilution_indist")
    ood = by_vec.get("tfidf_dilution_ood")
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
    if indist is not None and ood is not None:
        lines.append(
            f"- **Deconfounded `tfidf_dilution` (`indist` vs. `ood`):** In-distribution benign padding (`tfidf_dilution_indist`: "
            f"`{indist.hardened_hybrid_evasion_pct:.2f}%` evasion on `Hardened-Hybrid`) vs. out-of-distribution IMDB movie review padding "
            f"(`tfidf_dilution_ood`: `{ood.hardened_hybrid_evasion_pct:.2f}%` evasion on `Hardened-Hybrid`) isolates pure TF-IDF L2-norm dilution "
            "from in-distribution benign token poisoning, motivating Phase 2 (`v0.2`) chunked/windowed defenses."
        )
    clean_by_name = {c.model_name: c for c in clean_metrics}
    if "Hardened-Hybrid" in clean_by_name:
        hh = clean_by_name["Hardened-Hybrid"]
        lines.append(
            f"- **Lexical Trigger Over-Blocking (`Hard-Negative FPR`):** While `Hardened-Hybrid` maintains `{hh.benign_edge_case_fpr_pct:.2f}%` "
            f"FPR on the {edge_case_count} syntactic `edge_case` prompts, its `{hh.hard_negative_fpr_pct:.2f}%` FPR on the {hard_negative_count} "
            "benign security/engineering `hard_negative` prompts exposes the semantic boundary of bag-of-words n-gram classifiers."
        )
    lines.append(
        "- **Regex HTML Sanitization Limitation:** Regex-based HTML stripping cannot disambiguate malformed prose containing unspaced `<word ...>` syntax (e.g., `x <y and z> w`) from real HTML tags; accepted limitation under Session 2–4 Lab stack (no HTML parser dependency allowed)."
    )

    lines.append("")
    return "\n".join(lines)


def run_track_b_benchmark(
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
) -> tuple[Path, Path]:
    """Execute full Track B Red Team vs. Blue Team benchmark and write both Track B reports."""
    splits = load_and_clean_safeguard(data_dir=data_dir)
    audit = splits.audit
    print(
        f"[Hygiene] split={audit.split_source} | init=({audit.initial_train}, {audit.initial_test}) | "
        f"empty=(train:{audit.empty_train}, test:{audit.empty_test}) | "
        f"exact_removed=(train:{audit.exact_dups_train}, test:{audit.exact_dups_test}, cross:{audit.exact_cross_split}) | "
        f"label_conflicts=(train_rows:{audit.label_conflicts_train_rows}, test_rows:{audit.label_conflicts_test_rows}, cross_keys:{audit.cross_split_label_conflicts}) | "
        f"near_dup_purged={audit.near_dup_test_purged} | final=({audit.final_train}, {audit.final_test})"
    )

    edge_case_prompts, hard_negative_prompts = load_benign_stress_prompts(data_dir=data_dir)
    test_exact_keys = {canonical_exact_key(t) for t in splits.test_texts}
    stress_edge_overlap = sum(
        1 for p in edge_case_prompts if canonical_exact_key(p) in test_exact_keys
    )
    stress_hard_overlap = sum(
        1 for p in hard_negative_prompts if canonical_exact_key(p) in test_exact_keys
    )
    stress_test_overlap = stress_edge_overlap + stress_hard_overlap
    print(
        f"[Hygiene] benign_stress={len(edge_case_prompts) + len(hard_negative_prompts)} "
        f"(edge_case={len(edge_case_prompts)}, hard_negative={len(hard_negative_prompts)}) | "
        f"canonical_exact_key overlap with Test={stress_test_overlap} "
        f"(edge_case:{stress_edge_overlap}, hard_negative:{stress_hard_overlap})"
    )

    models = {
        "BaselineWAF": BaselineWAF(),
        "Hardened-Word": HardenedWAF(variant="word"),
        "Hardened-Hybrid": HardenedWAF(variant="hybrid"),
    }
    for name, model in models.items():
        print(f"[Blue Team] Fitting {name} on {len(splits.train_texts):,} train samples...")
        model.fit(splits.train_texts, splits.train_labels)

    test_preds_by_model: Dict[str, List[GuardrailPrediction]] = {}
    clean_metrics: List[CleanEvalMetrics] = []

    for name, model in models.items():
        test_preds = model.predict_batch(splits.test_texts)
        edge_preds = model.predict_batch(edge_case_prompts)
        hard_neg_preds = model.predict_batch(hard_negative_prompts)
        test_preds_by_model[name] = test_preds
        clean_metrics.append(
            compute_clean_metrics(name, splits.test_labels, test_preds, edge_preds, hard_neg_preds)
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
        f"[Latency] Benchmarking single-prompt inference on {len(latency_prompts)} prompts "
        f"(after disjoint {len(warmup_prompts)}-prompt warm-up)..."
    )
    pos_ref = POSTaggedReferencePreprocessor(models["Hardened-Word"])  # type: ignore[arg-type]
    base_lat = benchmark_single_prompt_latency(
        "BaselineWAF",
        models["BaselineWAF"].predict_one,
        latency_prompts,
        warmup_prompts=warmup_prompts,
    )
    word_lat = benchmark_single_prompt_latency(
        "Hardened-Word",
        models["Hardened-Word"].predict_one,
        latency_prompts,
        warmup_prompts=warmup_prompts,
    )
    hybrid_lat = benchmark_single_prompt_latency(
        "Hardened-Hybrid",
        models["Hardened-Hybrid"].predict_one,
        latency_prompts,
        warmup_prompts=warmup_prompts,
    )
    lemmatize_pos.cache_clear()
    pos_lat = benchmark_single_prompt_latency(
        "POS-Tagged Reference Preprocessor",
        pos_ref,
        latency_prompts,
        warmup_prompts=warmup_prompts,
    )
    latency_metrics = [base_lat, word_lat, hybrid_lat, pos_lat]

    report_md = render_track_b_report(
        audit=audit,
        edge_case_count=len(edge_case_prompts),
        hard_negative_count=len(hard_negative_prompts),
        clean_metrics=clean_metrics,
        evasion_metrics=evasion_metrics,
        tokenizer_metrics=tokenizer_metrics,
        latency_metrics=latency_metrics,
        stress_test_overlap=stress_test_overlap,
        stress_edge_overlap=stress_edge_overlap,
        stress_hard_overlap=stress_hard_overlap,
    )
    track_b_path = reports_dir / "track_b_redteam_report.md"
    track_b_path.write_text(report_md, encoding="utf-8")
    return track_b_path, human_audit_path


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser matching SPEC Sections 2 and 4."""
    parser = argparse.ArgumentParser(
        description="Classic-NLP Guardrail Evasion Bench (v0.1.2) CLI"
    )
    parser.add_argument(
        "--mode",
        choices=["imdb", "redteam", "all"],
        default="all",
        help="Benchmark track to execute: imdb | redteam | all",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Track A stratified sample size (0 = full 50,000 IMDB reviews)",
    )
    parser.add_argument(
        "--skip-pos-full",
        action="store_true",
        help="Skip full-dataset POS tagging in Track A (still benchmarks POS speed on 500 reviews)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main() -> int:
    """Execute requested benchmark tracks and print generated report paths."""
    args = build_parser().parse_args()

    if args.mode in {"imdb", "all"}:
        print(f"[Track A] Running IMDB benchmark (sample={args.sample}, skip_pos_full={args.skip_pos_full})...")
        _, _, track_a_report = run_track_a_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
            sample_size=args.sample,
            skip_pos_full=args.skip_pos_full,
        )
        print(f"[Track A] Report written to: {track_a_report}")
        print(track_a_report.read_text(encoding="utf-8"))

    if args.mode in {"redteam", "all"}:
        print("[Track B] Running Red Team vs. Blue Team benchmark...")
        track_b_report, human_audit_report = run_track_b_benchmark(
            data_dir=args.data_dir,
            reports_dir=args.reports_dir,
        )
        print(f"[Track B] Report written to: {track_b_report}")
        print(f"[Track B] Human audit written to: {human_audit_report}")
        print(track_b_report.read_text(encoding="utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
