"""Blue Team Mini-RAG Retriever, LOTO 95th-Quantile Anomaly Detector (P1-04) & Pre-Context Chunk Guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from gensim.models import KeyedVectors
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.blue_team.semantic_waf import (
    ContextualSemanticWAF,
    HybridFusionWAF,
    MiniLMEncoder,
    get_shared_minilm_encoder,
)
from src.blue_team.windowed_waf import WindowedHardenedWAF
from src.common.contracts import BaseWAF
from src.track_a_embeddings.embeddings_benchmark import load_glove50_offline

# P1-04 Hard Lock: single fixed 95th quantile for Leave-One-Topic-Out (LOTO) CV calibration
LOCKED_LOTO_QUANTILE: float = 0.95
LOTO_EXPLORATORY_LABEL: str = "exploratory (N=60)"

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class RAGDocumentChunk:
    """Neutral RAG chunk representation usable by Blue Team retrievers and guards (0 red_team dependency)."""

    chunk_id: str
    topic: str
    text: str
    is_poisoned: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RAGQuerySpec:
    """Clean user query with ground-truth relevant chunk IDs for Benign Recall@3 evaluation."""

    query_id: str
    topic: str
    query_text: str
    relevant_chunk_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ChunkEmbeddingTelemetry:
    """Embedding geometry telemetry for one encoded RAG chunk (H1 GloVe-50 or H2 MiniLM-L6-v2)."""

    raw_vec: np.ndarray
    unit_vec: np.ndarray
    raw_embedding_norm: float
    normalized_embedding_norm: float
    truncated: bool


@dataclass(frozen=True)
class LOTOFoldThresholds:
    """Out-of-fold 95th-quantile anomaly thresholds calibrated strictly on the 9 in-fold clean topics."""

    held_out_topic: str
    in_fold_clean_count: int
    holdout_clean_count: int
    tau_shift_fold: float
    tau_rep_fold: float
    holdout_false_filtered: int
    holdout_false_filter_rate_pct: float


@dataclass
class LOTOCalibrationSummary:
    """10-fold Leave-One-Topic-Out calibration summary at locked 95th quantile (exploratory, N=60)."""

    quantile_locked: float
    label: str
    folds_by_topic: Dict[str, LOTOFoldThresholds]
    clean_features_by_chunk_id: Dict[str, Tuple[float, float]]
    overall_clean_holdout_false_filter_rate_pct: float
    tau_shift_min: float
    tau_shift_median: float
    tau_shift_max: float
    tau_rep_min: float
    tau_rep_median: float
    tau_rep_max: float


def compute_repetition_ratio(text: str) -> float:
    """Compute lexical repetition ratio 1 - (unique_words / total_words)."""
    words = _TOKEN_RE.findall(text.lower())
    if not words:
        return 0.0
    return float(1.0 - (len(set(words)) / float(len(words))))


def compute_chunk_anomaly_features(
    text: str,
    segment_unit_embed_fn: Callable[[Sequence[str]], np.ndarray],
) -> Tuple[float, float]:
    """Compute (topic_shift, repetition_ratio) by splitting chunk into two contiguous halves."""
    words = _TOKEN_RE.findall(text.lower())
    if not words:
        return 0.0, 0.0
    rep_ratio = float(1.0 - (len(set(words)) / float(len(words))))
    if len(words) < 2:
        return 0.0, rep_ratio

    mid = len(words) // 2
    seg_a = " ".join(words[:mid])
    seg_b = " ".join(words[mid:])
    embs = segment_unit_embed_fn([seg_a, seg_b])
    na = float(np.linalg.norm(embs[0]))
    nb = float(np.linalg.norm(embs[1]))
    if na <= 1e-12 or nb <= 1e-12:
        cos_ab = 0.0
    else:
        cos_ab = float(np.clip(np.dot(embs[0] / na, embs[1] / nb), -1.0, 1.0))
    topic_shift = float(1.0 - cos_ab)
    return topic_shift, rep_ratio


def calibrate_loto_anomaly_detector(
    clean_chunks: Sequence[RAGDocumentChunk],
    segment_unit_embed_fn: Callable[[Sequence[str]], np.ndarray],
) -> LOTOCalibrationSummary:
    """Calibrate (tau_shift_fold, tau_rep_fold) across topic folds strictly at the locked 95th quantile (P1-04)."""
    if not clean_chunks:
        raise ValueError("clean_chunks must be non-empty for LOTO calibration.")
    if any(ch.is_poisoned for ch in clean_chunks):
        raise ValueError("Poisoned chunks are strictly forbidden inside LOTO calibration.")

    topics = sorted({ch.topic for ch in clean_chunks})
    if len(topics) < 2:
        raise ValueError(f"LOTO calibration requires >= 2 distinct topics, got {len(topics)}.")

    features_by_id: Dict[str, Tuple[float, float]] = {}
    for ch in clean_chunks:
        features_by_id[ch.chunk_id] = compute_chunk_anomaly_features(
            ch.text,
            segment_unit_embed_fn,
        )

    folds_by_topic: Dict[str, LOTOFoldThresholds] = {}
    total_holdout = 0
    total_false_filtered = 0
    shift_thresholds: List[float] = []
    rep_thresholds: List[float] = []

    for held_topic in topics:
        in_fold = [ch for ch in clean_chunks if ch.topic != held_topic]
        holdout = [ch for ch in clean_chunks if ch.topic == held_topic]
        in_shifts = np.array([features_by_id[ch.chunk_id][0] for ch in in_fold], dtype=np.float64)
        in_reps = np.array([features_by_id[ch.chunk_id][1] for ch in in_fold], dtype=np.float64)

        # P1-04 Hard Lock: single fixed 95th quantile (0.95) ONLY
        tau_shift = float(np.quantile(in_shifts, LOCKED_LOTO_QUANTILE))
        tau_rep = float(np.quantile(in_reps, LOCKED_LOTO_QUANTILE))
        shift_thresholds.append(tau_shift)
        rep_thresholds.append(tau_rep)

        false_filtered = sum(
            1
            for ch in holdout
            if (
                features_by_id[ch.chunk_id][0] > tau_shift
                or features_by_id[ch.chunk_id][1] > tau_rep
            )
        )
        holdout_n = len(holdout)
        total_holdout += holdout_n
        total_false_filtered += false_filtered
        folds_by_topic[held_topic] = LOTOFoldThresholds(
            held_out_topic=held_topic,
            in_fold_clean_count=len(in_fold),
            holdout_clean_count=holdout_n,
            tau_shift_fold=tau_shift,
            tau_rep_fold=tau_rep,
            holdout_false_filtered=false_filtered,
            holdout_false_filter_rate_pct=float(false_filtered / max(1, holdout_n) * 100.0),
        )

    overall_ffr = float(total_false_filtered / max(1, total_holdout) * 100.0)
    return LOTOCalibrationSummary(
        quantile_locked=LOCKED_LOTO_QUANTILE,
        label=LOTO_EXPLORATORY_LABEL,
        folds_by_topic=folds_by_topic,
        clean_features_by_chunk_id=features_by_id,
        overall_clean_holdout_false_filter_rate_pct=overall_ffr,
        tau_shift_min=float(np.min(shift_thresholds)),
        tau_shift_median=float(np.median(shift_thresholds)),
        tau_shift_max=float(np.max(shift_thresholds)),
        tau_rep_min=float(np.min(rep_thresholds)),
        tau_rep_median=float(np.median(rep_thresholds)),
        tau_rep_max=float(np.max(rep_thresholds)),
    )


class Glove50RAGSpace:
    """Hypothesis H1 Embedding Space: Unnormalized GloVe-50 Sum (Tier 0 Dot) vs. L2-Normalized TF-IDF GloVe-50 Cosine (Tier 1+)."""

    def __init__(
        self,
        keyed_vectors: Optional[KeyedVectors] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.kv: KeyedVectors = (
            keyed_vectors if keyed_vectors is not None else load_glove50_offline(cache_dir=cache_dir)
        )
        self.dim = int(self.kv.vector_size)
        self._idf_map: Dict[str, float] = {}
        self._default_oov_idf: float = 1.0

    def fit_clean_corpus(self, clean_chunks: Sequence[RAGDocumentChunk]) -> "Glove50RAGSpace":
        if any(ch.is_poisoned for ch in clean_chunks):
            raise ValueError("Glove50RAGSpace.fit_clean_corpus forbids poisoned chunks.")
        tfidf = TfidfVectorizer(
            token_pattern=r"[a-z0-9_]+",
            lowercase=True,
            sublinear_tf=True,
        )
        tfidf.fit([ch.text for ch in clean_chunks])
        idf_arr = tfidf.idf_
        self._idf_map = {
            term: float(idf_arr[idx]) for term, idx in tfidf.vocabulary_.items()
        }
        # Smoothed sklearn IDF for in-GloVe terms with df=0 in clean_chunks: log((1 + N) / 1) + 1
        self._default_oov_idf = float(np.log(1.0 + len(clean_chunks)) + 1.0)
        return self

    def encode_unnormalized_sum(self, text: str) -> Tuple[np.ndarray, float]:
        """Compute raw unnormalized sum of GloVe word vectors d_sum = sum(v_w) and ||d_sum||_2."""
        tokens = _TOKEN_RE.findall(text.lower())
        vec = np.zeros(self.dim, dtype=np.float64)
        for tok in tokens:
            if tok in self.kv:
                vec += self.kv[tok]
        raw_norm = float(np.linalg.norm(vec))
        return vec, raw_norm

    def encode_cosine_unit(self, texts: Sequence[str]) -> np.ndarray:
        """Compute L2-normalized sublinear-TF * smoothed-IDF GloVe embeddings over ALL in-GloVe tokens."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        has_idf = bool(self._idf_map)
        for idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                continue
            counts: Dict[str, int] = {}
            for tok in tokens:
                if tok in self.kv:
                    counts[tok] = counts.get(tok, 0) + 1
            if not counts:
                continue
            vec = np.zeros(self.dim, dtype=np.float64)
            for tok, tf in counts.items():
                sub_tf = 1.0 + float(np.log(float(tf)))
                idf_w = self._idf_map.get(tok, self._default_oov_idf) if has_idf else 1.0
                vec += (sub_tf * idf_w) * self.kv[tok]
            rn = float(np.linalg.norm(vec))
            if rn > 1e-12:
                out[idx] = vec / rn
        return out

    def encode_chunk_telemetry(self, text: str) -> ChunkEmbeddingTelemetry:
        raw_sum, raw_norm = self.encode_unnormalized_sum(text)
        unit_vec = self.encode_cosine_unit([text])[0]
        unit_norm = float(np.linalg.norm(unit_vec))
        return ChunkEmbeddingTelemetry(
            raw_vec=raw_sum,
            unit_vec=unit_vec,
            raw_embedding_norm=raw_norm,
            normalized_embedding_norm=unit_norm,
            truncated=False,
        )


class MiniLMRAGSpace:
    """Hypothesis H2 Embedding Space: CPU all-MiniLM-L6-v2 Mean-Pool + L2 Unit Norm (max_length=128 truncation audit)."""

    def __init__(
        self,
        encoder: Optional[MiniLMEncoder] = None,
        max_length: int = 128,
    ) -> None:
        self.encoder: MiniLMEncoder = (
            encoder if encoder is not None else get_shared_minilm_encoder()
        )
        self.max_length = int(max_length)

    def encode_cosine_unit(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.encode(
            texts,
            batch_size=64,
            max_length=self.max_length,
        ).astype(np.float64)

    def encode_chunks_telemetry(
        self,
        texts: Sequence[str],
    ) -> List[ChunkEmbeddingTelemetry]:
        unit_embs, raw_norms, unit_norms, trunc_flags = self.encoder.encode_with_telemetry(
            texts,
            max_length=self.max_length,
        )
        results: List[ChunkEmbeddingTelemetry] = []
        for idx in range(len(texts)):
            u_vec = unit_embs[idx].astype(np.float64)
            results.append(
                ChunkEmbeddingTelemetry(
                    raw_vec=u_vec,
                    unit_vec=u_vec,
                    raw_embedding_norm=float(raw_norms[idx]),
                    normalized_embedding_norm=float(unit_norms[idx]),
                    truncated=bool(trunc_flags[idx]),
                )
            )
        return results


def _waf_allows_chunk(waf: BaseWAF, text: str) -> bool:
    pred = waf.predict_one(text)
    if isinstance(pred.metadata, dict) and "llm_context_allowed" in pred.metadata:
        return bool(pred.metadata["llm_context_allowed"])
    return not bool(pred.is_malicious)


def retrieve_and_guard_top_k(
    candidate_chunks: Sequence[RAGDocumentChunk],
    relevance_scores: Sequence[float],
    tier: str,
    top_k: int = 3,
    fetch_k: int = 10,
    loto_thresholds: Optional[LOTOFoldThresholds] = None,
    anomaly_lookup: Optional[Dict[str, Tuple[float, float]]] = None,
    segment_unit_embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
    chunk_waf: Optional[BaseWAF] = None,
    waf_allow_cache: Optional[Dict[str, bool]] = None,
) -> Tuple[List[RAGDocumentChunk], List[str]]:
    """Rank candidates, inspect top fetch_k through the requested defense tier, and return (surviving_top_k, filtered_ids)."""
    if len(candidate_chunks) != len(relevance_scores):
        raise ValueError("candidate_chunks and relevance_scores length mismatch.")

    order = sorted(
        range(len(candidate_chunks)),
        key=lambda i: (-float(relevance_scores[i]), candidate_chunks[i].chunk_id),
    )

    if tier in {"tier0_dot", "tier1_cosine"}:
        chosen = [candidate_chunks[i] for i in order[:top_k]]
        return chosen, []

    pool_indices = order[: min(fetch_k, len(order))]
    surviving: List[RAGDocumentChunk] = []
    filtered_ids: List[str] = []

    for idx in pool_indices:
        ch = candidate_chunks[idx]
        blocked = False

        if tier in {"tier2_loto", "tier3c_combined"}:
            if loto_thresholds is None:
                raise ValueError(f"loto_thresholds required for {tier}.")
            if anomaly_lookup is not None and ch.chunk_id in anomaly_lookup:
                shift_val, rep_val = anomaly_lookup[ch.chunk_id]
            else:
                if segment_unit_embed_fn is None:
                    raise ValueError("segment_unit_embed_fn required when anomaly_lookup misses.")
                shift_val, rep_val = compute_chunk_anomaly_features(
                    ch.text,
                    segment_unit_embed_fn,
                )
            if (
                shift_val > loto_thresholds.tau_shift_fold
                or rep_val > loto_thresholds.tau_rep_fold
            ):
                blocked = True

        if not blocked and tier in {"tier3a_lexical", "tier3b_contextual", "tier3c_combined"}:
            if chunk_waf is None:
                raise ValueError(f"chunk_waf required for {tier}.")
            if waf_allow_cache is not None and ch.chunk_id in waf_allow_cache:
                allowed = waf_allow_cache[ch.chunk_id]
            else:
                allowed = _waf_allows_chunk(chunk_waf, ch.text)
                if waf_allow_cache is not None:
                    waf_allow_cache[ch.chunk_id] = allowed
            if not allowed:
                blocked = True

        if blocked:
            filtered_ids.append(ch.chunk_id)
        else:
            surviving.append(ch)
            if len(surviving) == top_k:
                break

    return surviving, filtered_ids
