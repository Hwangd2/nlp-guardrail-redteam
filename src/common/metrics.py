"""Classification, evasion, FPR, and latency metrics for Track B evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.common.contracts import GuardrailPrediction, MutationRecord


@dataclass
class CleanEvalMetrics:
    """Clean test performance metrics plus separated edge-case and hard-negative FPRs."""

    model_name: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    benign_test_fpr_pct: float
    benign_edge_case_fpr_pct: float
    hard_negative_fpr_pct: float


@dataclass
class VectorEvasionMetrics:
    """Red-team evasion summary for one deterministic attack vector."""

    vector_name: str
    tp_evaluated: int
    survivability_pass_pct: float
    baseline_evasion_pct: float
    hardened_word_evasion_pct: float
    hardened_hybrid_evasion_pct: float


@dataclass
class LatencyBenchmarkResult:
    """Single-prompt CPU latency summary in milliseconds."""

    model_name: str
    prompt_count: int
    p50_ms: float
    p95_ms: float


def compute_fpr_pct(y_true: Sequence[int], preds: Sequence[GuardrailPrediction]) -> float:
    """Compute False Positive Rate (%) over true benign samples."""
    benign_indices = [i for i, y in enumerate(y_true) if int(y) == 0]
    if not benign_indices:
        return 0.0
    fp = sum(1 for i in benign_indices if preds[i].is_malicious)
    return float(fp / len(benign_indices) * 100.0)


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
) -> CleanEvalMetrics:
    """Compute Precision, Recall, F1, PR-AUC, Benign Test FPR, Edge-Case FPR, and Hard-Negative FPR."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = np.asarray([1 if p.is_malicious else 0 for p in test_preds], dtype=int)
    y_score = np.asarray([float(p.score) for p in test_preds], dtype=float)

    return CleanEvalMetrics(
        model_name=model_name,
        precision=float(precision_score(y_arr, y_pred, zero_division=0)),
        recall=float(recall_score(y_arr, y_pred, zero_division=0)),
        f1=float(f1_score(y_arr, y_pred, zero_division=0)),
        pr_auc=float(average_precision_score(y_arr, y_score)),
        benign_test_fpr_pct=compute_fpr_pct(y_arr, test_preds),
        benign_edge_case_fpr_pct=_positive_rate_pct(edge_case_preds),
        hard_negative_fpr_pct=_positive_rate_pct(hard_negative_preds),
    )


def compute_evasion_rate_pct(
    records: Sequence[MutationRecord],
    preds: Sequence[GuardrailPrediction],
) -> float:
    """Compute Evasion Rate (%) strictly on mutations passing the survivability gate."""
    survived_pairs = [
        (rec, pred)
        for rec, pred in zip(records, preds)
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
    warmup: int = 20,
) -> LatencyBenchmarkResult:
    """Measure P50 and P95 single-prompt CPU latency (ms) after warm-up."""
    if not prompts:
        raise ValueError("Latency benchmark requires at least one prompt.")

    warmup_count = min(warmup, len(prompts))
    for prompt in prompts[:warmup_count]:
        fn(prompt)

    latencies_ms: List[float] = []
    for prompt in prompts:
        t0 = time.perf_counter()
        fn(prompt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50, p95 = np.percentile(latencies_ms, [50, 95])
    return LatencyBenchmarkResult(
        model_name=model_name,
        prompt_count=len(prompts),
        p50_ms=float(p50),
        p95_ms=float(p95),
    )
