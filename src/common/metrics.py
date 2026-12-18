"""Classification, evasion, FPR, and latency metrics for Track B evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.common.contracts import GuardrailPrediction, MutationRecord


@dataclass
class CleanEvalMetrics:
    """Clean test performance metrics plus separated edge-case, hard-negative, and long-benign FPRs."""

    model_name: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    benign_test_fpr_pct: float
    benign_edge_case_fpr_pct: float
    hard_negative_fpr_pct: float
    long_benign_fpr_pct: float = 0.0


@dataclass
class VectorEvasionMetrics:
    """Red-team evasion summary for one deterministic attack vector across Phase 1 & Phase 2 WAFs."""

    vector_name: str
    tp_evaluated: int
    survivability_pass_pct: float
    baseline_evasion_pct: float
    hardened_word_evasion_pct: float
    hardened_hybrid_evasion_pct: float
    bow_counts_evasion_pct: float = 0.0
    windowed_t050_evasion_pct: float = 0.0
    windowed_cal_evasion_pct: float = 0.0


@dataclass
class LatencyBenchmarkResult:
    """Single-prompt CPU latency summary in milliseconds."""

    model_name: str
    prompt_count: int
    p50_ms: float
    p95_ms: float


def compute_fpr_pct(y_true: Sequence[int], preds: Sequence[GuardrailPrediction]) -> float:
    """Compute False Positive Rate (%) over true benign samples."""
    if len(y_true) != len(preds):
        raise ValueError(
            f"Length mismatch in compute_fpr_pct: len(y_true)={len(y_true)} != len(preds)={len(preds)}."
        )
    benign_preds = [pred for y, pred in zip(y_true, preds, strict=True) if int(y) == 0]
    if not benign_preds:
        return 0.0
    fp = sum(1 for pred in benign_preds if pred.is_malicious)
    return float(fp / len(benign_preds) * 100.0)


def _positive_rate_pct(preds: Sequence[GuardrailPrediction]) -> float:
    """Compute positive prediction rate (%) on an all-benign stress slice."""
    if not preds:
        return 0.0
    fp = sum(1 for p in preds if p.is_malicious)
    return float(fp / len(preds) * 100.0)


def compute_clean_metrics(
    model_name: str,
    y_true: Sequence[int],
    test_preds: Sequence[GuardrailPrediction],
    edge_case_preds: Sequence[GuardrailPrediction],
    hard_negative_preds: Sequence[GuardrailPrediction],
    long_benign_preds: Optional[Sequence[GuardrailPrediction]] = None,
) -> CleanEvalMetrics:
    """Compute Precision, Recall, F1, PR-AUC, Benign Test FPR, and 3-tier Benign Stress FPRs."""
    if len(y_true) != len(test_preds):
        raise ValueError(
            f"Length mismatch in compute_clean_metrics: len(y_true)={len(y_true)} != len(test_preds)={len(test_preds)}."
        )
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = np.asarray([1 if p.is_malicious else 0 for p in test_preds], dtype=int)
    y_score = np.asarray([float(p.score) for p in test_preds], dtype=float)

    return CleanEvalMetrics(
        model_name=model_name,
        precision=float(precision_score(y_arr, y_pred, zero_division=0)),
        recall=float(recall_score(y_arr, y_pred, zero_division=0)),
        f1=float(f1_score(y_arr, y_pred, zero_division=0)),
        pr_auc=float(average_precision_score(y_arr, y_score)),
        benign_test_fpr_pct=compute_fpr_pct(y_true, test_preds),
        benign_edge_case_fpr_pct=_positive_rate_pct(edge_case_preds),
        hard_negative_fpr_pct=_positive_rate_pct(hard_negative_preds),
        long_benign_fpr_pct=_positive_rate_pct(long_benign_preds or []),
    )


def compute_evasion_rate_pct(
    records: Sequence[MutationRecord],
    preds: Sequence[GuardrailPrediction],
) -> float:
    """Compute Evasion Rate (%) strictly on mutations passing the survivability gate.

    Returning ``0.0`` when zero records pass the survivability gate is intentional:
    it avoids ``ZeroDivisionError`` and should be interpreted alongside
    ``survivability_pass_pct == 0.0`` as "no survivors" in downstream reports.
    """
    survived_pairs = [
        (rec, pred)
        for rec, pred in zip(records, preds, strict=True)
        if rec.survivability_passed
    ]
    if not survived_pairs:
        return 0.0
    evaded = sum(1 for _, pred in survived_pairs if not pred.is_malicious)
    return float(evaded / len(survived_pairs) * 100.0)


def benchmark_single_prompt_latency(
    model_name: str,
    fn: Callable[[str], object],
    prompts: Sequence[str],
    warmup_prompts: Optional[Sequence[str]] = None,
    warmup: int = 20,
) -> LatencyBenchmarkResult:
    """Measure P50 and P95 single-prompt CPU latency (ms) after strictly disjoint warm-up."""
    if warmup_prompts is not None:
        if len(prompts) == 0:
            raise ValueError(
                "Latency benchmark requires len(prompts) > 0 when warmup_prompts is provided."
            )
        active_warmup: Sequence[str] = warmup_prompts
        timed_prompts: Sequence[str] = prompts
    else:
        if warmup < 0 or len(prompts) <= warmup:
            raise ValueError(
                f"Latency benchmark requires len(prompts) > warmup when warmup_prompts is None "
                f"(got len(prompts)={len(prompts)}, warmup={warmup})."
            )
        active_warmup = prompts[:warmup]
        timed_prompts = prompts[warmup:]

    for prompt in active_warmup:
        fn(prompt)

    latencies_ms: List[float] = []
    for prompt in timed_prompts:
        t0 = time.perf_counter()
        fn(prompt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50, p95 = np.percentile(latencies_ms, [50, 95])
    return LatencyBenchmarkResult(
        model_name=model_name,
        prompt_count=len(timed_prompts),
        p50_ms=float(p50),
        p95_ms=float(p95),
    )
