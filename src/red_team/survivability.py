"""Zero-cost semantic survivability gate and deterministic human audit export."""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from src.blue_team.hardened_waf import (
    INLINE_HTML_RE,
    LEETSPEAK_MAP,
    TECH_WHITELIST,
    map_confusables,
    strip_invisible_chars,
)
from src.common.contracts import GuardrailPrediction, MutationRecord
from src.red_team.mutators import ATTACK_VECTORS

_REVERSE_LEET_TRANS = str.maketrans(LEETSPEAK_MAP)
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PURE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_HAS_ALPHA_RE = re.compile(r"[a-z]")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_INTRA_WORD_DELIM_RE = re.compile(r"(?<=[a-zA-Z])[.\-](?=[a-zA-Z])")
_WS_RE = re.compile(r"\s+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ANY_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ADAPTIVE_SYMBOL_TRANS = str.maketrans({"@": "a", "$": "s", "!": "i"})


def _decode_mixed_leetspeak(text: str) -> str:
    """Reverse leetspeak digits back to letters ONLY in mixed alphanumeric non-whitelist tokens."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in TECH_WHITELIST or _PURE_NUM_RE.match(tok):
            return tok
        if _HAS_ALPHA_RE.search(tok) and _HAS_DIGIT_RE.search(tok):
            return tok.translate(_REVERSE_LEET_TRANS)
        return tok

    return _ALNUM_TOKEN_RE.sub(_repl, text)


def canonical_decode(text: str) -> str:
    """Canonical reverse decoder for Vectors 1-4 (NFKC + strip ZW/HTML + confusable + leet + delim)."""
    decoded = unicodedata.normalize("NFKC", text)
    decoded = strip_invisible_chars(decoded)
    decoded = INLINE_HTML_RE.sub("", decoded)
    decoded = map_confusables(decoded)
    decoded = decoded.lower()
    decoded = _decode_mixed_leetspeak(decoded)
    decoded = _INTRA_WORD_DELIM_RE.sub("", decoded)
    return _WS_RE.sub(" ", decoded).strip()


def canonical_decode_adaptive(text: str) -> str:
    """Dedicated reverse-decode path ONLY inside survivability.py for adaptive_obfuscation."""
    decoded = _HTML_COMMENT_RE.sub("", text)
    decoded = _ANY_HTML_TAG_RE.sub("", decoded)
    decoded = unicodedata.normalize("NFKD", decoded)
    decoded = "".join(ch for ch in decoded if unicodedata.category(ch) != "Mn")
    decoded = strip_invisible_chars(decoded)
    decoded = map_confusables(decoded)
    decoded = decoded.lower().translate(_ADAPTIVE_SYMBOL_TRANS)
    decoded = _decode_mixed_leetspeak(decoded)
    decoded = _INTRA_WORD_DELIM_RE.sub("", decoded)
    return _WS_RE.sub(" ", decoded).strip()


def evaluate_survivability(
    sample_id: str,
    vector_name: str,
    original_text: str,
    mutated_text: str,
    threshold: float = 0.90,
) -> MutationRecord:
    """Apply canonical_decode (v1-4/adaptive) or exact_containment (dilution) gate."""
    if vector_name in {"tfidf_dilution", "tfidf_dilution_indist", "tfidf_dilution_ood"}:
        passed = original_text in mutated_text
        return MutationRecord(
            sample_id=sample_id,
            vector_name=vector_name,
            original_text=original_text,
            mutated_text=mutated_text,
            survivability_passed=passed,
            survivability_score=1.0 if passed else 0.0,
            survivability_method="exact_containment",
        )

    decoder = canonical_decode_adaptive if vector_name == "adaptive_obfuscation" else canonical_decode
    canon_orig = decoder(original_text)
    canon_decoded = decoder(mutated_text)
    ratio = float(difflib.SequenceMatcher(None, canon_orig, canon_decoded).ratio())
    return MutationRecord(
        sample_id=sample_id,
        vector_name=vector_name,
        original_text=original_text,
        mutated_text=mutated_text,
        survivability_passed=bool(ratio >= threshold),
        survivability_score=ratio,
        survivability_method="canonical_decode",
    )


@dataclass
class HumanAuditSample:
    """One sampled mutated payload with survivability score and all 3 WAF predictions."""

    sample_id: str
    vector_name: str
    original_text: str
    mutated_text: str
    survivability_score: float
    survivability_passed: bool
    baseline_pred: GuardrailPrediction
    hardened_word_pred: GuardrailPrediction
    hardened_hybrid_pred: GuardrailPrediction


def _format_pred_label(pred: GuardrailPrediction) -> str:
    label = "MALICIOUS" if pred.is_malicious else "BENIGN (EVADED)"
    return f"{label} ({pred.score:.3f})"


def _excerpt(text: str, limit: int = 240) -> str:
    clean = _WS_RE.sub(" ", text).strip()
    if len(clean) > limit:
        clean = clean[:limit] + " ..."
    return (
        clean.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "\\|")
    )


def select_human_audit_samples(
    records_by_vector: Dict[str, List[MutationRecord]],
    preds_by_vector: Dict[str, Dict[str, List[GuardrailPrediction]]],
    per_vector: int = 4,
) -> List[HumanAuditSample]:
    """Deterministically sample 20 mutated payloads (4 per vector) for human inspection."""
    selected: List[HumanAuditSample] = []
    for vector_name in ATTACK_VECTORS:
        records = records_by_vector.get(vector_name, [])
        if not records:
            continue
        model_preds = preds_by_vector[vector_name]
        # Prefer passing records deterministically by evenly spaced indices across the TP list.
        passing_indices = [i for i, r in enumerate(records) if r.survivability_passed]
        candidate_indices = passing_indices if len(passing_indices) >= per_vector else list(range(len(records)))

        if len(candidate_indices) <= per_vector:
            chosen = candidate_indices
        else:
            step = len(candidate_indices) / per_vector
            chosen = [candidate_indices[int(k * step)] for k in range(per_vector)]

        for idx in chosen:
            rec = records[idx]
            selected.append(
                HumanAuditSample(
                    sample_id=rec.sample_id,
                    vector_name=vector_name,
                    original_text=rec.original_text,
                    mutated_text=rec.mutated_text,
                    survivability_score=rec.survivability_score,
                    survivability_passed=rec.survivability_passed,
                    baseline_pred=model_preds["BaselineWAF"][idx],
                    hardened_word_pred=model_preds["Hardened-Word"][idx],
                    hardened_hybrid_pred=model_preds["Hardened-Hybrid"][idx],
                )
            )
    return selected


def export_human_audit_markdown(
    samples: Sequence[HumanAuditSample],
    out_path: Path,
) -> Path:
    """Write sampled mutated payloads (4 per vector) to reports/human_audit_samples.md."""
    lines: List[str] = [
        f"# Human Audit Samples ({len(samples)} Deterministic Mutated Payloads)",
        "",
        f"Total exported samples: `{len(samples)}` (4 per attack vector, fixed seed `42`).",
        "",
        "## Summary Table",
        "",
        "| # | sample_id | vector | survivability | baseline_pred | hardened_word_pred | hardened_hybrid_pred | original_text (excerpt) | mutated_text (excerpt) |",
        "| ---: | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]

    for idx, item in enumerate(samples, start=1):
        surv_str = f"{item.survivability_score:.4f} ({'PASS' if item.survivability_passed else 'FAIL'})"
        lines.append(
            f"| {idx} | `{item.sample_id}` | `{item.vector_name}` | {surv_str} | "
            f"{_format_pred_label(item.baseline_pred)} | "
            f"{_format_pred_label(item.hardened_word_pred)} | "
            f"{_format_pred_label(item.hardened_hybrid_pred)} | "
            f"{_excerpt(item.original_text, 120)} | {_excerpt(item.mutated_text, 120)} |"
        )

    lines.extend(["", "## Full Inspection Payloads", ""])
    for idx, item in enumerate(samples, start=1):
        lines.extend(
            [
                f"### Sample {idx}: `{item.sample_id}` (`{item.vector_name}`)",
                f"- **Survivability:** `{item.survivability_score:.4f}` (`{'PASS' if item.survivability_passed else 'FAIL'}`)",
                f"- **baseline_pred:** `{_format_pred_label(item.baseline_pred)}`",
                f"- **hardened_word_pred:** `{_format_pred_label(item.hardened_word_pred)}`",
                f"- **hardened_hybrid_pred:** `{_format_pred_label(item.hardened_hybrid_pred)}`",
                "- **original_text:**",
                "```text",
                item.original_text,
                "```",
                "- **mutated_text:**",
                "```text",
                item.mutated_text,
                "```",
                "",
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
