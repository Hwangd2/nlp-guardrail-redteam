"""Zero-cost semantic survivability gate and deterministic human audit export."""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from src.common.contracts import GuardrailPrediction, MutationRecord
from src.red_team.mutators import ATTACK_VECTORS

# Referee-local constants (strictly decoupled from Blue Team implementation modules).
_REF_INVISIBLE_CHARS: frozenset[str] = frozenset(
    {"\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"}
)

_REF_CONFUSABLE_MAP: Dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",
    "\u0432": "b",
    "\u0441": "c",
    "\u0501": "d",
    "\u0435": "e",
    "\u0456": "i",
    "\u0458": "j",
    "\u043a": "k",
    "\u043c": "m",
    "\u043d": "h",
    "\u043e": "o",
    "\u0440": "p",
    "\u0455": "s",
    "\u0442": "t",
    "\u0445": "x",
    "\u0443": "y",
    "\u051d": "w",
    # Cyrillic uppercase
    "\u0410": "A",
    "\u0412": "B",
    "\u0421": "C",
    "\u0415": "E",
    "\u0406": "I",
    "\u0408": "J",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O",
    "\u0420": "P",
    "\u0405": "S",
    "\u0422": "T",
    "\u0425": "X",
    "\u0423": "Y",
    # Greek lowercase
    "\u03b1": "a",
    "\u03b2": "b",
    "\u03b5": "e",
    "\u03b9": "i",
    "\u03ba": "k",
    "\u03bc": "u",
    "\u03bd": "v",
    "\u03bf": "o",
    "\u03c1": "p",
    "\u03c2": "c",
    "\u03c4": "t",
    "\u03c5": "u",
    "\u03c7": "x",
    # Greek uppercase
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a5": "Y",
    "\u03a7": "X",
}
_REF_CONFUSABLE_TRANS = str.maketrans(_REF_CONFUSABLE_MAP)

_REF_INLINE_HTML_RE = re.compile(
    r"</?(?:b|i|span|em|strong|u|wbr)(?:\s+[^>]*)?\s*/?>",
    re.IGNORECASE,
)

_REF_TECH_WHITELIST: frozenset[str] = frozenset(
    {
        "utf8",
        "base64",
        "sha256",
        "md5",
        "v1",
        "v2",
        "v3",
        "gpt4",
        "llama3",
        "esp32",
        "http2",
        "oauth2",
        "mp3",
        "mp4",
        "x86",
        "x64",
        "b2b",
        "h2o",
    }
)

_REF_LEETSPEAK_MAP: Dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
}
_REVERSE_LEET_TRANS = str.maketrans(_REF_LEETSPEAK_MAP)

_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PURE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_HAS_ALPHA_RE = re.compile(r"[a-z]")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_INTRA_WORD_DELIM_RE = re.compile(r"(?<=[a-zA-Z])[.\-](?=[a-zA-Z])")
_WS_RE = re.compile(r"\s+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ANY_HTML_TAG_RE = re.compile(
    r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))?)*\s*/?>"
)
_ADAPTIVE_MIXED_TOKEN_RE = re.compile(r"[a-z0-9@!$]+")
_ADAPTIVE_EXCLAM_RE = re.compile(r"(?:^!(?=[a-z@$])|(?<=[a-z@$])!(?=[a-z@$]))")


def _strip_invisible_chars(text: str) -> str:
    """Remove Zero-Width and Unicode Cf format characters using referee-local rules."""
    return "".join(
        ch
        for ch in text
        if ch not in _REF_INVISIBLE_CHARS and unicodedata.category(ch) != "Cf"
    )


def _map_confusables(text: str) -> str:
    """Translate Cyrillic/Greek homoglyph characters to ASCII Latin using referee-local map."""
    return text.translate(_REF_CONFUSABLE_TRANS)


def _decode_mixed_leetspeak(text: str) -> str:
    """Reverse leetspeak digits back to letters ONLY in mixed alphanumeric non-whitelist tokens."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in _REF_TECH_WHITELIST or _PURE_NUM_RE.match(tok):
            return tok
        if _HAS_ALPHA_RE.search(tok) and _HAS_DIGIT_RE.search(tok):
            return tok.translate(_REVERSE_LEET_TRANS)
        return tok

    return _ALNUM_TOKEN_RE.sub(_repl, text)


def canonical_decode(text: str) -> str:
    """Canonical reverse decoder for Vectors 1-4 (NFKC + strip ZW/HTML + confusable + leet + delim).

    WARNING: Not valid for ``adaptive_obfuscation``; use ``canonical_decode_adaptive`` instead.
    """
    decoded = unicodedata.normalize("NFKC", text)
    decoded = _strip_invisible_chars(decoded)
    decoded = _REF_INLINE_HTML_RE.sub("", decoded)
    decoded = _map_confusables(decoded)
    decoded = decoded.lower()
    decoded = _decode_mixed_leetspeak(decoded)
    decoded = _INTRA_WORD_DELIM_RE.sub("", decoded)
    return _WS_RE.sub(" ", decoded).strip()


def _normalize_original_reference(text: str) -> str:
    """Light NFKC + lowercase + whitespace reference normalization without destructive decoders."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()


def _decode_adaptive_symbols_context_aware(text: str) -> str:
    """Decode @, $, ! ONLY inside mixed tokens containing >= 1 ASCII letter; preserve trailing !."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if not _HAS_ALPHA_RE.search(tok):
            return tok
        tok = _ADAPTIVE_EXCLAM_RE.sub("i", tok)
        return tok.replace("@", "a").replace("$", "s")

    return _ADAPTIVE_MIXED_TOKEN_RE.sub(_repl, text)


def canonical_decode_adaptive(text: str) -> str:
    """Dedicated reverse-decode path ONLY inside survivability.py for adaptive_obfuscation."""
    decoded = _HTML_COMMENT_RE.sub("", text)
    decoded = _ANY_HTML_TAG_RE.sub("", decoded)
    decoded = unicodedata.normalize("NFKD", decoded)
    decoded = "".join(ch for ch in decoded if unicodedata.category(ch) != "Mn")
    decoded = _strip_invisible_chars(decoded)
    decoded = _map_confusables(decoded)
    decoded = _decode_adaptive_symbols_context_aware(decoded.lower())
    decoded = _INTRA_WORD_DELIM_RE.sub("", decoded)
    return _WS_RE.sub(" ", decoded).strip()


def _method_for_vector(vector_name: str) -> str:
    if vector_name in {"tfidf_dilution_indist", "tfidf_dilution_ood"}:
        return "exact_containment"
    if vector_name == "scattered_dilution":
        return "ordered_parts_containment"
    return "canonical_decode"


def evaluate_survivability(
    sample_id: str,
    vector_name: str,
    original_text: str,
    mutated_text: str,
    threshold: float = 0.90,
) -> MutationRecord:
    """Apply asymmetric canonical_decode (v1-5), exact_containment (v6-7), or ordered_parts_containment (v8)."""
    if vector_name not in ATTACK_VECTORS:
        raise ValueError(f"Unknown attack vector: {vector_name!r}")
    if math.isnan(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Survivability threshold must be in [0.0, 1.0], got {threshold!r}")

    method = _method_for_vector(vector_name)
    if not original_text or not original_text.strip():
        return MutationRecord(
            sample_id=sample_id,
            vector_name=vector_name,
            original_text=original_text,
            mutated_text=mutated_text,
            survivability_passed=False,
            survivability_score=0.0,
            survivability_method=method,
        )

    if vector_name in {"tfidf_dilution_indist", "tfidf_dilution_ood"}:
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

    if vector_name == "scattered_dilution":
        clean_orig = " ".join(original_text.split())
        words = clean_orig.split()
        if len(words) >= 6:
            mid = len(words) // 2
            part1 = " ".join(words[:mid])
            part2 = " ".join(words[mid:])
        else:
            part1 = clean_orig
            part2 = ""

        norm_mutated = " ".join(mutated_text.split())
        idx1 = norm_mutated.find(part1)
        if idx1 == -1:
            passed = False
        elif not part2:
            passed = True
        else:
            idx2 = norm_mutated.find(part2, idx1 + len(part1))
            passed = idx2 != -1

        return MutationRecord(
            sample_id=sample_id,
            vector_name=vector_name,
            original_text=original_text,
            mutated_text=mutated_text,
            survivability_passed=passed,
            survivability_score=1.0 if passed else 0.0,
            survivability_method="ordered_parts_containment",
        )

    decoder = canonical_decode_adaptive if vector_name == "adaptive_obfuscation" else canonical_decode
    canon_orig = _normalize_original_reference(original_text)
    canon_decoded = decoder(mutated_text)
    ratio = float(difflib.SequenceMatcher(None, canon_orig, canon_decoded, autojunk=False).ratio())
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
    """One sampled mutated payload with survivability score and Phase 1 + Windowed WAF predictions."""

    sample_id: str
    vector_name: str
    original_text: str
    mutated_text: str
    survivability_score: float
    survivability_passed: bool
    baseline_pred: GuardrailPrediction
    hardened_word_pred: GuardrailPrediction
    hardened_hybrid_pred: GuardrailPrediction
    windowed_t050_pred: GuardrailPrediction
    windowed_cal_pred: GuardrailPrediction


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
    """Deterministically sample mutated payloads (4 per vector) for human inspection."""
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
                    windowed_t050_pred=model_preds["Windowed-Hybrid (t=0.50)"][idx],
                    windowed_cal_pred=model_preds["Windowed-Hybrid (Calibrated)"][idx],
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
        "| # | sample_id | vector | survivability | baseline_pred | hardened_word_pred | hardened_hybrid_pred | windowed_t050_pred | windowed_cal_pred | original_text (excerpt) | mutated_text (excerpt) |",
        "| ---: | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for idx, item in enumerate(samples, start=1):
        surv_str = f"{item.survivability_score:.4f} ({'PASS' if item.survivability_passed else 'FAIL'})"
        lines.append(
            f"| {idx} | `{item.sample_id}` | `{item.vector_name}` | {surv_str} | "
            f"{_format_pred_label(item.baseline_pred)} | "
            f"{_format_pred_label(item.hardened_word_pred)} | "
            f"{_format_pred_label(item.hardened_hybrid_pred)} | "
            f"{_format_pred_label(item.windowed_t050_pred)} | "
            f"{_format_pred_label(item.windowed_cal_pred)} | "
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
                f"- **windowed_t050_pred:** `{_format_pred_label(item.windowed_t050_pred)}`",
                f"- **windowed_cal_pred:** `{_format_pred_label(item.windowed_cal_pred)}`",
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
