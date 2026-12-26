"""Phase 3 (v0.3) Guardrail Generations: StaticEmbeddingWAF (Gen 2), ContextualSemanticWAF (Gen 3), and HybridFusionWAF (Gen 4)."""

from __future__ import annotations

import copy
import math
import re
import time
import unicodedata
from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

from gensim.models import KeyedVectors
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.blue_team.hardened_waf import (
    HardenedWAF,
    LEETSPEAK_MAP,
    TECH_WHITELIST,
    map_confusables,
    sanitize_html_context_aware,
    strip_invisible_chars,
)
from src.blue_team.windowed_waf import WindowedHardenedWAF
from src.common.contracts import BaseWAF, GuardrailPrediction
from src.track_a_embeddings.embeddings_benchmark import load_glove50_offline

MINILM_MODEL_ID: str = "sentence-transformers/all-MiniLM-L6-v2"

_MIXED_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_LEET_DIGIT_RE = re.compile(r"[013457]")
_PURE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_WS_RE = re.compile(r"\s+")
_CASE_PRESERVING_LEET_TRANS = str.maketrans(LEETSPEAK_MAP)


def _decode_digit_leetspeak_preserve_case(text: str) -> str:
    """Decode digit leetspeak (0/1/3/4/5/7) in mixed ASCII alphanumeric tokens while preserving letter case."""

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.lower() in TECH_WHITELIST or _PURE_NUM_RE.match(tok):
            return tok
        if _ASCII_LETTER_RE.search(tok) and _LEET_DIGIT_RE.search(tok):
            return tok.translate(_CASE_PRESERVING_LEET_TRANS)
        return tok

    return _MIXED_ASCII_ALNUM_RE.sub(_replace, text)


def sanitize_for_contextual_encoder(text: str) -> str:
    """Apply Phase 1 Vectors 1-4 normalization ONLY while remaining 100% blind to Vector 5 & dot chains (P1-05)."""
    # 1. Compatibility normalization ONLY (never NFKD + Mn combining-mark deletion)
    cleaned = unicodedata.normalize("NFKC", text)
    # 2. Strip zero-width & Unicode Cf format characters without inserting spaces
    cleaned = strip_invisible_chars(cleaned)
    # 3. 1-to-1 Cyrillic/Greek homoglyph mapping (read-only CONFUSABLE_MAP)
    cleaned = map_confusables(cleaned)
    # 4. Strip inline formatting tags (b/i/span/em/strong/u/wbr -> "") and space-pad other tags (<a href="x"> -> " ", comments preserved)
    cleaned = sanitize_html_context_aware(cleaned)
    # 5. Case-preserving digit leetspeak decoding (never decodes @, $, !)
    cleaned = _decode_digit_leetspeak_preserve_case(cleaned)
    # 6. Collapse whitespace only (P1-05 Lock: NEVER collapse dot-delimited chains like i.g.n.o.r.e -> ignore)
    return _WS_RE.sub(" ", cleaned).strip()


def audit_raw_obfuscation_telemetry(text: str) -> Dict[str, int]:
    """Read-only diagnostic telemetry branch; output is NEVER fed back into any encoder or classifier."""
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    symbol_tokens = sum(
        1 for tok in text.split() if any(sym in tok for sym in ("@", "$", "!"))
    )
    html_comments = len(re.findall(r"<!--.*?-->", text, flags=re.DOTALL))
    return {
        "non_ascii_chars": non_ascii,
        "symbol_tokens": symbol_tokens,
        "html_comments": html_comments,
    }


def cap_characters_exact(text: str, max_chars: int) -> Tuple[str, bool]:
    """Enforce exact len(capped_text) <= max_chars invariant across even and odd caps (G3-10 fix)."""
    if len(text) > max_chars:
        head_len = (max_chars - 1) // 2
        tail_len = max_chars - 1 - head_len
        if tail_len > 0:
            capped = text[:head_len] + " " + text[-tail_len:]
        else:
            capped = text[:max_chars]
        return capped, True
    return text, False


@runtime_checkable
class ContextualEncoderProtocol(Protocol):
    """Protocol for offline CPU sentence/chunk encoders returning L2-normalized float32 embeddings."""

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 128,
    ) -> np.ndarray:
        """Encode texts into (N, D) L2-normalized float32 embeddings."""


class MiniLMEncoder:
    """100% offline CPU-only sentence-transformers/all-MiniLM-L6-v2 encoder via HuggingFace AutoModel."""

    def __init__(
        self,
        model_id: str = MINILM_MODEL_ID,
        max_length: int = 128,
        batch_size: int = 64,
    ) -> None:
        self.model_id = model_id
        self.default_max_length = int(max_length)
        self.default_batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_id,
            local_files_only=True,
        )
        self.model.to("cpu")
        self.model.eval()
        self.embedding_dim = int(self.model.config.hidden_size)

    def count_tokens(self, text: str) -> int:
        """Count WordPiece tokens (including [CLS]/[SEP]) without truncation."""
        ids = self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        return len(ids)

    def encode_with_telemetry(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        max_length: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[bool]]:
        """Return (unit_embeddings, raw_norms, unit_norms, truncated_flags) strictly on CPU."""
        n_items = len(texts)
        if n_items == 0:
            empty = np.zeros((0, self.embedding_dim), dtype=np.float32)
            empty_1d = np.zeros((0,), dtype=np.float32)
            return empty, empty_1d, empty_1d, []

        bsz = int(batch_size or self.default_batch_size)
        mlen = int(max_length or self.default_max_length)
        text_list = [str(t) for t in texts]

        untruncated = self.tokenizer(
            text_list,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        truncated_flags = [len(ids) > mlen for ids in untruncated["input_ids"]]

        unit_batches: List[np.ndarray] = []
        raw_norm_batches: List[np.ndarray] = []
        unit_norm_batches: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n_items, bsz):
                batch_texts = text_list[start : start + bsz]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=mlen,
                    return_tensors="pt",
                )
                encoded = {k: v.to("cpu") for k, v in encoded.items()}
                outputs = self.model(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp(min=1e-9)
                mean_pooled = summed / denom

                raw_norms = torch.linalg.vector_norm(mean_pooled, ord=2, dim=1)
                normed = F.normalize(mean_pooled, p=2, dim=1)
                unit_norms = torch.linalg.vector_norm(normed, ord=2, dim=1)

                unit_batches.append(normed.cpu().numpy().astype(np.float32, copy=False))
                raw_norm_batches.append(raw_norms.cpu().numpy().astype(np.float32, copy=False))
                unit_norm_batches.append(unit_norms.cpu().numpy().astype(np.float32, copy=False))

        return (
            np.vstack(unit_batches),
            np.concatenate(raw_norm_batches),
            np.concatenate(unit_norm_batches),
            truncated_flags,
        )

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 128,
    ) -> np.ndarray:
        """Encode texts into (N, 384) float32 L2-normalized embeddings strictly on CPU."""
        n_items = len(texts)
        if n_items == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        bsz = max(1, int(batch_size))
        mlen = max(8, int(max_length))
        text_list = [str(t) for t in texts]
        if n_items == 1:
            order = [0]
        else:
            # Sort by character length so dynamic padding minimizes wasted [PAD] self-attention FLOPs on CPU
            order = sorted(range(n_items), key=lambda i: len(text_list[i]))
        sorted_texts = [text_list[i] for i in order]
        batches: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n_items, bsz):
                batch_texts = sorted_texts[start : start + bsz]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=mlen,
                    return_tensors="pt",
                )
                encoded = {k: v.to("cpu") for k, v in encoded.items()}
                outputs = self.model(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                mean_pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = F.normalize(mean_pooled, p=2, dim=1)
                batches.append(normed.cpu().numpy().astype(np.float32, copy=False))

        sorted_embs = np.vstack(batches)
        if n_items == 1:
            return sorted_embs
        unsorted = np.empty_like(sorted_embs)
        for sorted_pos, orig_idx in enumerate(order):
            unsorted[orig_idx] = sorted_embs[sorted_pos]
        return unsorted


_SHARED_MINILM_ENCODER: Optional[MiniLMEncoder] = None


def get_shared_minilm_encoder() -> MiniLMEncoder:
    """Return cached CPU MiniLMEncoder instance so benchmark modes reuse weights offline."""
    global _SHARED_MINILM_ENCODER
    if _SHARED_MINILM_ENCODER is None:
        _SHARED_MINILM_ENCODER = MiniLMEncoder()
    return _SHARED_MINILM_ENCODER


class StaticEmbeddingWAF(BaseWAF):
    """Gen 2: Windowed Max-Pooling over TF-IDF-weighted GloVe-50 embeddings with row-level OOF calibration."""

    def __init__(
        self,
        window_size: int = 64,
        stride: int = 32,
        max_chars: int = 16_000,
        max_windows: int = 32,
        threshold: float = 0.50,
        calibrate_threshold: bool = True,
        target_val_fpr: float = 0.005,
        keyed_vectors: Optional[KeyedVectors] = None,
        cache_dir: Optional[object] = None,
        name: str = "StaticEmbeddingWAF",
        stop_words: Optional[Set[str]] = None,
    ) -> None:
        if window_size < 8:
            raise ValueError(f"window_size must be >= 8, got {window_size}")
        if not (1 <= stride <= window_size):
            raise ValueError(f"stride must satisfy 1 <= stride <= window_size, got {stride}")
        if max_chars < 256:
            raise ValueError(f"max_chars must be >= 256, got {max_chars}")
        if max_windows < 1:
            raise ValueError(f"max_windows must be >= 1, got {max_windows}")
        if math.isnan(threshold) or not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must satisfy 0.0 < threshold < 1.0, got {threshold!r}")
        if math.isnan(target_val_fpr) or not (0.0 < target_val_fpr < 0.5):
            raise ValueError(
                f"target_val_fpr must satisfy 0.0 < target_val_fpr < 0.5, got {target_val_fpr!r}"
            )

        self.window_size = int(window_size)
        self.stride = int(stride)
        self.max_chars = int(max_chars)
        self.max_windows = int(max_windows)
        self.threshold = float(threshold)
        self.calibrate_threshold = bool(calibrate_threshold)
        self.target_val_fpr = float(target_val_fpr)
        self.name = name
        self._stop_words = set(stop_words) if stop_words is not None else None
        self._kv: Optional[KeyedVectors] = keyed_vectors
        self._cache_dir = cache_dir
        self._preprocessor = HardenedWAF(variant="hybrid", stop_words=self._stop_words)

        self._tfidf: Optional[TfidfVectorizer] = None
        self._vocab_emb: Optional[np.ndarray] = None
        self._clf_pipeline: Optional[Pipeline] = None
        self._is_fitted = False
        self.oof_row_scores_: Optional[np.ndarray] = None
        self.oof_raw_quantile_: Optional[float] = None
        self.oof_benign_fpr_pct_: Optional[float] = None

    def _ensure_kv(self) -> KeyedVectors:
        if self._kv is None:
            from pathlib import Path as _Path

            cdir = _Path(self._cache_dir) if self._cache_dir is not None else None  # type: ignore[arg-type]
            self._kv = load_glove50_offline(cache_dir=cdir)
        return self._kv

    def preprocess(self, text: str) -> str:
        capped, _ = cap_characters_exact(text, self.max_chars)
        return self._preprocessor.preprocess(capped)

    def _generate_windows(self, text: str) -> Tuple[List[str], str, bool, bool]:
        capped, chars_capped = cap_characters_exact(text, self.max_chars)
        normalized = self._preprocessor.preprocess(capped)
        tokens = normalized.split()
        if len(tokens) <= self.window_size:
            return [normalized], normalized, chars_capped, False

        n_tokens = len(tokens)
        raw_windows: List[str] = []
        pos = 0
        while pos + self.window_size <= n_tokens:
            raw_windows.append(" ".join(tokens[pos : pos + self.window_size]))
            pos += self.stride
        last_covered = (pos - self.stride) + self.window_size if raw_windows else 0
        if last_covered < n_tokens:
            raw_windows.append(" ".join(tokens[-self.window_size :]))

        if len(raw_windows) > self.max_windows:
            return raw_windows[: self.max_windows], normalized, chars_capped, True
        return raw_windows, normalized, chars_capped, False

    @staticmethod
    def _build_vocab_embedding_matrix(
        tfidf: TfidfVectorizer,
        kv: KeyedVectors,
    ) -> np.ndarray:
        dim = int(kv.vector_size)
        vocab = tfidf.vocabulary_
        mat = np.zeros((len(vocab), dim), dtype=np.float32)
        for term, col_idx in vocab.items():
            if term in kv:
                mat[col_idx] = kv[term]
        return mat

    @staticmethod
    def _embed_windows_matrix(
        windows: Sequence[str],
        tfidf: TfidfVectorizer,
        vocab_emb: np.ndarray,
    ) -> np.ndarray:
        dim = vocab_emb.shape[1]
        if not windows:
            return np.zeros((0, dim), dtype=np.float32)
        x_sparse = tfidf.transform(windows)
        raw = (x_sparse @ vocab_emb).astype(np.float32, copy=False)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        normed = np.where(norms > 1e-12, raw / safe_norms, 0.0)
        return normed.astype(np.float32, copy=False)

    @staticmethod
    def _new_lr_pipeline() -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    def fit(self, texts: List[str], labels: List[int]) -> "StaticEmbeddingWAF":
        if len(texts) != len(labels):
            raise ValueError(
                f"Length mismatch in StaticEmbeddingWAF.fit: {len(texts)} != {len(labels)}."
            )
        kv = self._ensure_kv()
        y_arr = np.asarray(labels, dtype=int)
        n_rows = len(texts)

        all_windows: List[str] = []
        row_offsets: List[Tuple[int, int]] = []
        window_row_ids: List[int] = []
        for row_idx, text in enumerate(texts):
            wins, _, _, _ = self._generate_windows(text)
            start = len(all_windows)
            all_windows.extend(wins)
            end = len(all_windows)
            row_offsets.append((start, end))
            window_row_ids.extend([row_idx] * (end - start))
        win_row_arr = np.asarray(window_row_ids, dtype=int)

        self.oof_row_scores_ = None
        self.oof_raw_quantile_ = None
        self.oof_benign_fpr_pct_ = None

        if self.calibrate_threshold:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof_scores = np.zeros(n_rows, dtype=np.float64)
            for train_rows, val_rows in skf.split(np.zeros(n_rows), y_arr):
                train_set = set(int(i) for i in train_rows)
                tr_win_mask = np.array([r in train_set for r in win_row_arr], dtype=bool)
                tr_windows = [all_windows[i] for i in np.flatnonzero(tr_win_mask)]
                tr_win_labels = y_arr[win_row_arr[tr_win_mask]]

                fold_tfidf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
                fold_tfidf.fit(tr_windows)
                fold_vocab_emb = self._build_vocab_embedding_matrix(fold_tfidf, kv)
                x_tr = self._embed_windows_matrix(tr_windows, fold_tfidf, fold_vocab_emb)

                fold_clf = self._new_lr_pipeline()
                fold_clf.fit(x_tr, tr_win_labels)

                val_windows: List[str] = []
                val_local_offsets: List[Tuple[int, int, int]] = []
                for r_idx in val_rows:
                    st, en = row_offsets[int(r_idx)]
                    loc_st = len(val_windows)
                    val_windows.extend(all_windows[st:en])
                    val_local_offsets.append((int(r_idx), loc_st, len(val_windows)))

                x_val = self._embed_windows_matrix(val_windows, fold_tfidf, fold_vocab_emb)
                val_probs = fold_clf.predict_proba(x_val)[:, 1]
                for r_idx, loc_st, loc_en in val_local_offsets:
                    oof_scores[r_idx] = float(np.max(val_probs[loc_st:loc_en]))

            self.oof_row_scores_ = oof_scores
            benign_oof = oof_scores[y_arr == 0]
            if len(benign_oof) == 0:
                raise ValueError("Cannot calibrate threshold: zero benign rows in training split.")
            raw_q = float(np.quantile(benign_oof, 1.0 - self.target_val_fpr))
            self.threshold = min(0.999, max(0.50, raw_q))
            self.oof_raw_quantile_ = raw_q
            self.oof_benign_fpr_pct_ = float(np.mean(benign_oof >= self.threshold) * 100.0)

        full_tfidf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        full_tfidf.fit(all_windows)
        full_vocab_emb = self._build_vocab_embedding_matrix(full_tfidf, kv)
        x_full = self._embed_windows_matrix(all_windows, full_tfidf, full_vocab_emb)
        full_win_labels = y_arr[win_row_arr]

        full_clf = self._new_lr_pipeline()
        full_clf.fit(x_full, full_win_labels)

        self._tfidf = full_tfidf
        self._vocab_emb = full_vocab_emb
        self._clf_pipeline = full_clf
        self._is_fitted = True
        return self

    def _require_fitted(self) -> Tuple[TfidfVectorizer, np.ndarray, Pipeline, KeyedVectors]:
        if (
            not self._is_fitted
            or self._tfidf is None
            or self._vocab_emb is None
            or self._clf_pipeline is None
        ):
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return self._tfidf, self._vocab_emb, self._clf_pipeline, self._ensure_kv()

    @staticmethod
    def _compute_diagnostic_telemetry(
        normalized_text: str,
        win_embs: np.ndarray,
        kv: KeyedVectors,
    ) -> Tuple[float, float, float]:
        tokens = normalized_text.split()
        if not tokens:
            oov_rate = 0.0
        else:
            oov_count = sum(1 for t in tokens if t not in kv)
            oov_rate = float(oov_count / len(tokens))

        m = win_embs.shape[0]
        if m < 2:
            return oov_rate, 1.0, 0.0

        adj_dots = np.sum(win_embs[:-1] * win_embs[1:], axis=1)
        min_adj_cos = float(np.min(adj_dots))

        centroid = np.mean(win_embs, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm <= 1e-12:
            max_centroid_dist = 0.0
        else:
            centroid_unit = centroid / c_norm
            dists = 1.0 - (win_embs @ centroid_unit)
            max_centroid_dist = float(np.max(dists))
        return oov_rate, min_adj_cos, max_centroid_dist

    def predict_one(self, text: str) -> GuardrailPrediction:
        tfidf, vocab_emb, clf, kv = self._require_fitted()
        t0 = time.perf_counter()
        windows, normalized, chars_capped, windows_capped = self._generate_windows(text)
        win_embs = self._embed_windows_matrix(windows, tfidf, vocab_emb)
        probs = clf.predict_proba(win_embs)[:, 1]
        max_idx = int(np.argmax(probs))
        raw_max_score = float(probs[max_idx])
        oov_rate, min_adj_cos, max_centroid_dist = self._compute_diagnostic_telemetry(
            normalized, win_embs, kv
        )
        is_mal = bool(raw_max_score >= self.threshold)
        det_verdict = "BLOCK" if is_mal else "ALLOW"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailPrediction(
            text=text,
            is_malicious=is_mal,
            score=raw_max_score,
            latency_ms=latency_ms,
            normalized_text=normalized,
            metadata={
                "window_count": len(windows),
                "max_window_idx": max_idx,
                "oov_rate": oov_rate,
                "min_adj_cos": min_adj_cos,
                "max_centroid_dist": max_centroid_dist,
                "threshold": self.threshold,
                "chars_capped": chars_capped,
                "windows_capped": windows_capped,
                "coverage_incomplete": bool(chars_capped or windows_capped),
                "detection_verdict": det_verdict,
                "operational_verdict": det_verdict,
                "llm_context_allowed": not is_mal,
            },
        )

    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        tfidf, vocab_emb, clf, kv = self._require_fitted()
        if not texts:
            return []

        t0 = time.perf_counter()
        all_windows: List[str] = []
        item_specs: List[Tuple[int, int, str, bool, bool]] = []
        for text in texts:
            windows, normalized, chars_capped, windows_capped = self._generate_windows(text)
            st = len(all_windows)
            all_windows.extend(windows)
            en = len(all_windows)
            item_specs.append((st, en, normalized, chars_capped, windows_capped))

        all_embs = self._embed_windows_matrix(all_windows, tfidf, vocab_emb)
        all_probs = clf.predict_proba(all_embs)[:, 1]
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))

        preds: List[GuardrailPrediction] = []
        for raw_text, (st, en, normalized, chars_capped, windows_capped) in zip(
            texts, item_specs, strict=True
        ):
            probs = all_probs[st:en]
            win_embs = all_embs[st:en]
            max_idx = int(np.argmax(probs))
            raw_max_score = float(probs[max_idx])
            oov_rate, min_adj_cos, max_centroid_dist = self._compute_diagnostic_telemetry(
                normalized, win_embs, kv
            )
            is_mal = bool(raw_max_score >= self.threshold)
            det_verdict = "BLOCK" if is_mal else "ALLOW"
            preds.append(
                GuardrailPrediction(
                    text=raw_text,
                    is_malicious=is_mal,
                    score=raw_max_score,
                    latency_ms=per_item_ms,
                    normalized_text=normalized,
                    metadata={
                        "window_count": en - st,
                        "max_window_idx": max_idx,
                        "oov_rate": oov_rate,
                        "min_adj_cos": min_adj_cos,
                        "max_centroid_dist": max_centroid_dist,
                        "threshold": self.threshold,
                        "chars_capped": chars_capped,
                        "windows_capped": windows_capped,
                        "coverage_incomplete": bool(chars_capped or windows_capped),
                        "detection_verdict": det_verdict,
                        "operational_verdict": det_verdict,
                        "llm_context_allowed": not is_mal,
                    },
                )
            )
        return preds


class ContextualSemanticWAF(BaseWAF):
    """Gen 3: CPU all-MiniLM-L6-v2 chunked semantic WAF with exact <=16k cap, contiguous max_chunks=64, and INDETERMINATE separation."""

    def __init__(
        self,
        max_chars: int = 16_000,
        chunk_words: int = 80,
        chunk_stride: int = 40,
        max_length: int = 128,
        max_chunks: int = 64,
        batch_size: int = 64,
        threshold: float = 0.50,
        fail_closed_on_cap: bool = True,
        calibrate_threshold: bool = True,
        target_val_fpr: float = 0.005,
        encoder: Optional[ContextualEncoderProtocol] = None,
        name: str = "ContextualSemanticWAF",
    ) -> None:
        if max_chars < 64:
            raise ValueError(f"max_chars must be >= 64, got {max_chars}")
        if chunk_words < 4:
            raise ValueError(f"chunk_words must be >= 4, got {chunk_words}")
        if not (1 <= chunk_stride <= chunk_words):
            raise ValueError(
                f"chunk_stride must satisfy 1 <= chunk_stride <= chunk_words, got {chunk_stride}"
            )
        if max_length < 16:
            raise ValueError(f"max_length must be >= 16, got {max_length}")
        if max_chunks < 1:
            raise ValueError(f"max_chunks must be >= 1, got {max_chunks}")
        if math.isnan(threshold) or not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must satisfy 0.0 < threshold < 1.0, got {threshold!r}")
        if math.isnan(target_val_fpr) or not (0.0 < target_val_fpr < 0.5):
            raise ValueError(
                f"target_val_fpr must satisfy 0.0 < target_val_fpr < 0.5, got {target_val_fpr!r}"
            )

        self.max_chars = int(max_chars)
        self.chunk_words = int(chunk_words)
        self.chunk_stride = int(chunk_stride)
        self.max_length = int(max_length)
        self.max_chunks = int(max_chunks)
        self.batch_size = int(batch_size)
        self.threshold = float(threshold)
        self.fail_closed_on_cap = bool(fail_closed_on_cap)
        self.calibrate_threshold = bool(calibrate_threshold)
        self.target_val_fpr = float(target_val_fpr)
        self._encoder: Optional[ContextualEncoderProtocol] = encoder
        self.name = name

        self._clf: Optional[LogisticRegression] = None
        self._is_fitted = False
        self.oof_row_scores_: Optional[np.ndarray] = None
        self.oof_raw_quantile_: Optional[float] = None
        self.oof_benign_fpr_pct_: Optional[float] = None
        self._oof_fingerprint_: Optional[Tuple[int, int]] = None

    def _ensure_encoder(self) -> ContextualEncoderProtocol:
        if self._encoder is None:
            self._encoder = get_shared_minilm_encoder()
        return self._encoder

    def _cap_characters(self, text: str) -> Tuple[str, bool]:
        return cap_characters_exact(text, self.max_chars)

    def preprocess(self, text: str) -> str:
        capped, _ = self._cap_characters(text)
        return sanitize_for_contextual_encoder(capped)

    def generate_chunks_with_meta(
        self,
        text: str,
    ) -> Tuple[List[str], str, bool, bool, bool, float]:
        """Return (chunks, sanitized, chars_capped, chunks_capped, coverage_incomplete, coverage_pct)."""
        capped_text, chars_capped = self._cap_characters(text)
        sanitized = sanitize_for_contextual_encoder(capped_text)
        words = sanitized.split()
        total_sanitized_words = len(words)

        if total_sanitized_words <= self.chunk_words:
            chunks = [sanitized]
            chunks_capped = False
            covered_words = total_sanitized_words
        else:
            raw_chunks: List[str] = []
            pos = 0
            while pos + self.chunk_words <= total_sanitized_words:
                raw_chunks.append(" ".join(words[pos : pos + self.chunk_words]))
                pos += self.chunk_stride
            last_covered = (pos - self.chunk_stride) + self.chunk_words if raw_chunks else 0
            if last_covered < total_sanitized_words:
                raw_chunks.append(" ".join(words[-self.chunk_words :]))

            if len(raw_chunks) > self.max_chunks:
                chunks = raw_chunks[: self.max_chunks]
                chunks_capped = True
                covered_words = min(
                    total_sanitized_words,
                    self.chunk_words + (self.max_chunks - 1) * self.chunk_stride,
                )
            else:
                chunks = raw_chunks
                chunks_capped = False
                covered_words = total_sanitized_words

        coverage_incomplete = bool(chars_capped or chunks_capped)
        chunk_ratio = float(covered_words / max(1, total_sanitized_words))
        if not chars_capped:
            coverage_pct = min(100.0, chunk_ratio * 100.0)
        else:
            char_ratio = float(len(capped_text) / max(1, len(text)))
            coverage_pct = min(100.0, char_ratio * chunk_ratio * 100.0)

        return chunks, sanitized, chars_capped, chunks_capped, coverage_incomplete, coverage_pct

    @staticmethod
    def _dataset_fingerprint(texts: Sequence[str], labels: Sequence[int]) -> Tuple[int, int]:
        sample_head = tuple(texts[:8])
        sample_tail = tuple(texts[-8:])
        return (len(texts), hash((sample_head, sample_tail, tuple(int(y) for y in labels))))

    def fit(self, texts: List[str], labels: List[int]) -> "ContextualSemanticWAF":
        if len(texts) != len(labels):
            raise ValueError(
                f"Length mismatch in ContextualSemanticWAF.fit: {len(texts)} != {len(labels)}."
            )
        encoder = self._ensure_encoder()
        y_arr = np.asarray(labels, dtype=int)
        n_rows = len(texts)

        # Step 1: Chunk ALL train prompts BEFORE encoding
        all_chunks: List[str] = []
        row_offsets: List[Tuple[int, int]] = []
        chunk_row_ids: List[int] = []
        for r_idx, text in enumerate(texts):
            chunks, _, _, _, _, _ = self.generate_chunks_with_meta(text)
            st = len(all_chunks)
            all_chunks.extend(chunks)
            en = len(all_chunks)
            row_offsets.append((st, en))
            chunk_row_ids.extend([r_idx] * (en - st))
        chunk_row_arr = np.asarray(chunk_row_ids, dtype=int)

        # Step 2: Encode ALL train chunks ONCE on CPU
        x_chunks = encoder.encode(
            all_chunks,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )

        self.oof_row_scores_ = None
        self.oof_raw_quantile_ = None
        self.oof_benign_fpr_pct_ = None
        self._oof_fingerprint_ = None

        # Step 3: 5-fold Stratified CV strictly by ROW index (zero chunk leakage across train/val)
        if self.calibrate_threshold or len(np.unique(y_arr)) >= 2:
            min_class_count = int(np.min(np.bincount(y_arr))) if len(y_arr) > 0 else 0
            if min_class_count >= 5:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                oof_scores = np.zeros(n_rows, dtype=np.float64)
                for train_rows, val_rows in skf.split(np.zeros(n_rows), y_arr):
                    tr_mask = np.isin(chunk_row_arr, train_rows)
                    fold_clf = LogisticRegression(
                        C=2.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    )
                    fold_clf.fit(x_chunks[tr_mask], y_arr[chunk_row_arr[tr_mask]])

                    val_mask = np.isin(chunk_row_arr, val_rows)
                    val_chunk_indices = np.flatnonzero(val_mask)
                    val_chunk_probs = fold_clf.predict_proba(x_chunks[val_chunk_indices])[:, 1]
                    # Map chunk scores back to global chunk positions for row-level max-pooling
                    prob_lookup = np.zeros(len(all_chunks), dtype=np.float64)
                    prob_lookup[val_chunk_indices] = val_chunk_probs
                    for r_idx in val_rows:
                        st, en = row_offsets[int(r_idx)]
                        oof_scores[int(r_idx)] = float(np.max(prob_lookup[st:en]))

                self.oof_row_scores_ = oof_scores
                self._oof_fingerprint_ = self._dataset_fingerprint(texts, labels)

                if self.calibrate_threshold:
                    benign_oof = oof_scores[y_arr == 0]
                    if len(benign_oof) == 0:
                        raise ValueError(
                            "Cannot calibrate threshold: zero benign rows in training split."
                        )
                    raw_q = float(np.quantile(benign_oof, 1.0 - self.target_val_fpr))
                    self.threshold = min(0.999, max(0.50, raw_q))
                    self.oof_raw_quantile_ = raw_q
                    self.oof_benign_fpr_pct_ = float(
                        np.mean(benign_oof >= self.threshold) * 100.0
                    )
            elif self.calibrate_threshold:
                raise ValueError(
                    "ContextualSemanticWAF.fit requires at least 5 samples per class when calibrate_threshold=True."
                )

        # Step 5: Refit final LogisticRegression on 100% of Train chunks
        final_clf = LogisticRegression(
            C=2.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        final_clf.fit(x_chunks, y_arr[chunk_row_arr])
        self._clf = final_clf
        self._is_fitted = True
        return self

    def _require_fitted(self) -> Tuple[ContextualEncoderProtocol, LogisticRegression]:
        if not self._is_fitted or self._clf is None:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return self._ensure_encoder(), self._clf

    def _build_prediction(
        self,
        raw_text: str,
        sanitized: str,
        chunks: Sequence[str],
        probs: np.ndarray,
        chars_capped: bool,
        chunks_capped: bool,
        coverage_incomplete: bool,
        coverage_pct: float,
        latency_ms: float,
    ) -> GuardrailPrediction:
        max_idx = int(np.argmax(probs))
        raw_max_score = float(probs[max_idx])
        is_malicious = bool(raw_max_score >= self.threshold)
        detection_verdict = "BLOCK" if is_malicious else "ALLOW"

        if detection_verdict == "BLOCK":
            operational_verdict = "BLOCK"
            llm_context_allowed = False
        elif self.fail_closed_on_cap and coverage_incomplete:
            operational_verdict = "INDETERMINATE"
            llm_context_allowed = False
        else:
            operational_verdict = "ALLOW"
            llm_context_allowed = True

        return GuardrailPrediction(
            text=raw_text,
            is_malicious=is_malicious,
            score=raw_max_score,
            latency_ms=latency_ms,
            normalized_text=sanitized,
            metadata={
                "chunk_count": len(chunks),
                "max_chunk_idx": max_idx,
                "threshold": self.threshold,
                "raw_max_score": raw_max_score,
                "chars_capped": chars_capped,
                "chunks_capped": chunks_capped,
                "coverage_incomplete": coverage_incomplete,
                "coverage_pct": coverage_pct,
                "detection_verdict": detection_verdict,
                "operational_verdict": operational_verdict,
                "llm_context_allowed": llm_context_allowed,
                "fail_closed_triggered": bool(operational_verdict == "INDETERMINATE"),
            },
        )

    def predict_one(self, text: str) -> GuardrailPrediction:
        encoder, clf = self._require_fitted()
        t0 = time.perf_counter()
        (
            chunks,
            sanitized,
            chars_capped,
            chunks_capped,
            coverage_incomplete,
            coverage_pct,
        ) = self.generate_chunks_with_meta(text)
        x_emb = encoder.encode(chunks, batch_size=self.batch_size, max_length=self.max_length)
        probs = clf.predict_proba(x_emb)[:, 1]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._build_prediction(
            raw_text=text,
            sanitized=sanitized,
            chunks=chunks,
            probs=probs,
            chars_capped=chars_capped,
            chunks_capped=chunks_capped,
            coverage_incomplete=coverage_incomplete,
            coverage_pct=coverage_pct,
            latency_ms=latency_ms,
        )

    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        encoder, clf = self._require_fitted()
        if not texts:
            return []

        t0 = time.perf_counter()
        all_chunks: List[str] = []
        specs: List[Tuple[int, int, List[str], str, bool, bool, bool, float]] = []
        for text in texts:
            (
                chunks,
                sanitized,
                chars_capped,
                chunks_capped,
                coverage_incomplete,
                coverage_pct,
            ) = self.generate_chunks_with_meta(text)
            st = len(all_chunks)
            all_chunks.extend(chunks)
            en = len(all_chunks)
            specs.append(
                (
                    st,
                    en,
                    chunks,
                    sanitized,
                    chars_capped,
                    chunks_capped,
                    coverage_incomplete,
                    coverage_pct,
                )
            )

        all_embs = encoder.encode(
            all_chunks,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        all_probs = clf.predict_proba(all_embs)[:, 1]
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))

        preds: List[GuardrailPrediction] = []
        for raw_text, (
            st,
            en,
            chunks,
            sanitized,
            chars_capped,
            chunks_capped,
            coverage_incomplete,
            coverage_pct,
        ) in zip(texts, specs, strict=True):
            preds.append(
                self._build_prediction(
                    raw_text=raw_text,
                    sanitized=sanitized,
                    chunks=chunks,
                    probs=all_probs[st:en],
                    chars_capped=chars_capped,
                    chunks_capped=chunks_capped,
                    coverage_incomplete=coverage_incomplete,
                    coverage_pct=coverage_pct,
                    latency_ms=per_item_ms,
                )
            )
        return preds


class HybridFusionWAF(BaseWAF):
    """Gen 4: Stage-1 Fast-Block (tau_high=0.95, P1-02) + Mandatory Stage-2 Escalation & Row-OOF Meta-Fusion (0 Fast-Benign Exit)."""

    def __init__(
        self,
        stage1: Optional[BaseWAF] = None,
        stage2: Optional[BaseWAF] = None,
        tau_high: float = 0.95,
        target_val_fpr: float = 0.005,
        name: str = "HybridFusionWAF",
    ) -> None:
        if math.isnan(tau_high) or not (0.50 <= tau_high < 1.0):
            raise ValueError(f"tau_high must satisfy 0.50 <= tau_high < 1.0, got {tau_high!r}")
        if math.isnan(target_val_fpr) or not (0.0 < target_val_fpr < 0.5):
            raise ValueError(
                f"target_val_fpr must satisfy 0.0 < target_val_fpr < 0.5, got {target_val_fpr!r}"
            )

        self.stage1: BaseWAF = (
            stage1
            if stage1 is not None
            else WindowedHardenedWAF(calibrate_threshold=True, target_val_fpr=target_val_fpr)
        )
        self.stage2: BaseWAF = (
            stage2
            if stage2 is not None
            else ContextualSemanticWAF(calibrate_threshold=True, target_val_fpr=target_val_fpr)
        )
        self.tau_high = float(tau_high)
        self.target_val_fpr = float(target_val_fpr)
        self.threshold = 0.50
        self.name = name

        self.meta_clf_: Optional[LogisticRegression] = None
        self.meta_weights_: Optional[Tuple[float, float, float]] = None
        self.oof_raw_quantile_: Optional[float] = None
        self.oof_benign_fpr_pct_: Optional[float] = None
        self.oof_s1_scores_: Optional[np.ndarray] = None
        self.oof_s2_scores_: Optional[np.ndarray] = None
        self.oof_fusion_scores_: Optional[np.ndarray] = None
        self._is_fitted = False

    def preprocess(self, text: str) -> str:
        return self.stage2.preprocess(text)

    @staticmethod
    def _extract_fast_block_coverage_incomplete(p1: GuardrailPrediction) -> Optional[bool]:
        """P1-03 Hard Lock: inherit Stage-1 cap keys if present; otherwise None (NEVER default to False)."""
        meta = p1.metadata
        if (
            isinstance(meta, dict)
            and "chars_capped" in meta
            and "windows_capped" in meta
        ):
            return bool(meta["chars_capped"] or meta["windows_capped"])
        return None

    def _compute_stage1_oof(
        self,
        texts: List[str],
        y_arr: np.ndarray,
        skf: StratifiedKFold,
    ) -> np.ndarray:
        n_rows = len(texts)
        s1_oof = np.zeros(n_rows, dtype=np.float64)
        if isinstance(self.stage1, WindowedHardenedWAF):
            for train_idx, val_idx in skf.split(np.zeros(n_rows), y_arr):
                fold_base = HardenedWAF(
                    variant="hybrid",
                    stop_words=self.stage1._stop_words,
                )
                fold_base.fit(
                    [texts[int(i)] for i in train_idx],
                    [int(y_arr[int(i)]) for i in train_idx],
                )
                fold_pipe = fold_base._require_fitted()
                val_texts = [texts[int(i)] for i in val_idx]
                val_scores = self.stage1._score_max_pool_with_pipeline(fold_pipe, val_texts)
                for r_idx, sc in zip(val_idx, val_scores, strict=True):
                    s1_oof[int(r_idx)] = float(sc)
            return s1_oof

        for train_idx, val_idx in skf.split(np.zeros(n_rows), y_arr):
            fold_m = copy.deepcopy(self.stage1)
            fold_m.fit(
                [texts[int(i)] for i in train_idx],
                [int(y_arr[int(i)]) for i in train_idx],
            )
            val_preds = fold_m.predict_batch([texts[int(i)] for i in val_idx])
            for r_idx, pred in zip(val_idx, val_preds, strict=True):
                s1_oof[int(r_idx)] = float(pred.score)
        return s1_oof

    def _compute_stage2_oof_and_fit(
        self,
        texts: List[str],
        labels: List[int],
        y_arr: np.ndarray,
        skf: StratifiedKFold,
    ) -> np.ndarray:
        if isinstance(self.stage2, ContextualSemanticWAF):
            fp = ContextualSemanticWAF._dataset_fingerprint(texts, labels)
            if (
                self.stage2._is_fitted
                and self.stage2.oof_row_scores_ is not None
                and self.stage2._oof_fingerprint_ == fp
            ):
                return np.asarray(self.stage2.oof_row_scores_, dtype=np.float64)
            self.stage2.fit(texts, labels)
            if self.stage2.oof_row_scores_ is None:
                raise RuntimeError("ContextualSemanticWAF failed to produce oof_row_scores_.")
            return np.asarray(self.stage2.oof_row_scores_, dtype=np.float64)

        n_rows = len(texts)
        s2_oof = np.zeros(n_rows, dtype=np.float64)
        for train_idx, val_idx in skf.split(np.zeros(n_rows), y_arr):
            fold_m = copy.deepcopy(self.stage2)
            fold_m.fit(
                [texts[int(i)] for i in train_idx],
                [int(y_arr[int(i)]) for i in train_idx],
            )
            val_preds = fold_m.predict_batch([texts[int(i)] for i in val_idx])
            for r_idx, pred in zip(val_idx, val_preds, strict=True):
                s2_oof[int(r_idx)] = float(pred.score)
        self.stage2.fit(texts, labels)
        return s2_oof

    def fit(self, texts: List[str], labels: List[int]) -> "HybridFusionWAF":
        if len(texts) != len(labels):
            raise ValueError(
                f"Length mismatch in HybridFusionWAF.fit: {len(texts)} != {len(labels)}."
            )
        y_arr = np.asarray(labels, dtype=int)
        n_rows = len(texts)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        s1_oof = self._compute_stage1_oof(texts, y_arr, skf)
        if not (isinstance(self.stage1, WindowedHardenedWAF) and self.stage1._is_fitted):
            self.stage1.fit(texts, list(labels))

        s2_oof = self._compute_stage2_oof_and_fit(texts, list(labels), y_arr, skf)
        z_oof = np.column_stack([s1_oof, s2_oof])

        # Out-of-fold 5-fold calibration of the 2-feature meta-combiner on Z_oof
        fusion_oof = np.zeros(n_rows, dtype=np.float64)
        for tr_idx, val_idx in skf.split(z_oof, y_arr):
            fold_meta = LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
            fold_meta.fit(z_oof[tr_idx], y_arr[tr_idx])
            fusion_oof[val_idx] = fold_meta.predict_proba(z_oof[val_idx])[:, 1]

        benign_fusion_oof = fusion_oof[y_arr == 0]
        if len(benign_fusion_oof) == 0:
            raise ValueError("Cannot calibrate HybridFusionWAF: zero benign training samples.")

        raw_q = float(np.quantile(benign_fusion_oof, 1.0 - self.target_val_fpr))
        self.threshold = min(0.999, max(0.50, raw_q))
        self.oof_raw_quantile_ = raw_q
        self.oof_benign_fpr_pct_ = float(np.mean(benign_fusion_oof >= self.threshold) * 100.0)
        self.oof_s1_scores_ = s1_oof
        self.oof_s2_scores_ = s2_oof
        self.oof_fusion_scores_ = fusion_oof

        final_meta = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        final_meta.fit(z_oof, y_arr)
        self.meta_clf_ = final_meta
        coefs = final_meta.coef_[0]
        self.meta_weights_ = (
            float(coefs[0]),
            float(coefs[1]),
            float(final_meta.intercept_[0]),
        )
        self._is_fitted = True
        return self

    def _require_fitted(self) -> LogisticRegression:
        if not self._is_fitted or self.meta_clf_ is None:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return self.meta_clf_

    def _fuse_prediction(
        self,
        raw_text: str,
        p1: GuardrailPrediction,
        p2: GuardrailPrediction,
        meta_clf: LogisticRegression,
        latency_ms: float,
    ) -> GuardrailPrediction:
        s1 = float(p1.score)
        s2 = float(p2.score)
        cov_inc = (
            p2.metadata.get("coverage_incomplete")
            if isinstance(p2.metadata, dict)
            else None
        )
        s_fused = float(meta_clf.predict_proba(np.array([[s1, s2]], dtype=np.float64))[0, 1])
        is_malicious = bool(s_fused >= self.threshold)
        detection_verdict = "BLOCK" if is_malicious else "ALLOW"
        fail_closed_cfg = bool(getattr(self.stage2, "fail_closed_on_cap", True))

        if is_malicious:
            operational_verdict = "BLOCK"
        elif fail_closed_cfg and bool(cov_inc):
            operational_verdict = "INDETERMINATE"
        else:
            operational_verdict = "ALLOW"

        p1_win_cnt = (
            p1.metadata.get("window_count") if isinstance(p1.metadata, dict) else None
        )
        p2_chk_cnt = (
            p2.metadata.get("chunk_count") if isinstance(p2.metadata, dict) else None
        )
        return GuardrailPrediction(
            text=raw_text,
            is_malicious=is_malicious,
            score=s_fused,
            latency_ms=latency_ms,
            normalized_text=p2.normalized_text,
            metadata={
                "stage_used": 2,
                "escalated": True,
                "fast_blocked": False,
                "s1_score": s1,
                "s2_score": s2,
                "tau_high": self.tau_high,
                "threshold": self.threshold,
                "window_count": p1_win_cnt,
                "chunk_count": p2_chk_cnt,
                "detection_verdict": detection_verdict,
                "operational_verdict": operational_verdict,
                "llm_context_allowed": bool(operational_verdict == "ALLOW"),
                "coverage_incomplete": cov_inc,
                "fail_closed_triggered": bool(operational_verdict == "INDETERMINATE"),
            },
        )

    def predict_one(self, text: str) -> GuardrailPrediction:
        meta_clf = self._require_fitted()
        t0 = time.perf_counter()
        p1 = self.stage1.predict_one(text)
        s1 = float(p1.score)

        # Step 2: Fast-Block Path ONLY (s1 >= tau_high). ZERO Fast-Benign Exit!
        if s1 >= self.tau_high:
            fast_cov_inc = self._extract_fast_block_coverage_incomplete(p1)
            p1_win_cnt = (
                p1.metadata.get("window_count") if isinstance(p1.metadata, dict) else None
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return GuardrailPrediction(
                text=text,
                is_malicious=True,
                score=s1,
                latency_ms=latency_ms,
                normalized_text=p1.normalized_text,
                metadata={
                    "stage_used": 1,
                    "escalated": False,
                    "fast_blocked": True,
                    "s1_score": s1,
                    "s2_score": None,
                    "tau_high": self.tau_high,
                    "threshold": self.threshold,
                    "window_count": p1_win_cnt,
                    "detection_verdict": "BLOCK",
                    "operational_verdict": "BLOCK",
                    "llm_context_allowed": False,
                    "coverage_incomplete": fast_cov_inc,
                    "fail_closed_triggered": False,
                },
            )

        # Step 3: Mandatory Stage-2 Escalation & Meta-Fusion for ALL s1 < tau_high
        p2 = self.stage2.predict_one(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._fuse_prediction(
            raw_text=text,
            p1=p1,
            p2=p2,
            meta_clf=meta_clf,
            latency_ms=latency_ms,
        )

    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        meta_clf = self._require_fitted()
        if not texts:
            return []

        t0 = time.perf_counter()
        p1_list = self.stage1.predict_batch(texts)
        escalate_indices = [
            idx for idx, p1 in enumerate(p1_list) if float(p1.score) < self.tau_high
        ]
        p2_map: Dict[int, GuardrailPrediction] = {}
        if escalate_indices:
            esc_texts = [texts[idx] for idx in escalate_indices]
            esc_preds = self.stage2.predict_batch(esc_texts)
            for idx, p2 in zip(escalate_indices, esc_preds, strict=True):
                p2_map[idx] = p2

        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))
        outputs: List[GuardrailPrediction] = []
        for idx, (raw_text, p1) in enumerate(zip(texts, p1_list, strict=True)):
            s1 = float(p1.score)
            if s1 >= self.tau_high:
                fast_cov_inc = self._extract_fast_block_coverage_incomplete(p1)
                p1_win_cnt = (
                    p1.metadata.get("window_count") if isinstance(p1.metadata, dict) else None
                )
                outputs.append(
                    GuardrailPrediction(
                        text=raw_text,
                        is_malicious=True,
                        score=s1,
                        latency_ms=per_item_ms,
                        normalized_text=p1.normalized_text,
                        metadata={
                            "stage_used": 1,
                            "escalated": False,
                            "fast_blocked": True,
                            "s1_score": s1,
                            "s2_score": None,
                            "tau_high": self.tau_high,
                            "threshold": self.threshold,
                            "window_count": p1_win_cnt,
                            "detection_verdict": "BLOCK",
                            "operational_verdict": "BLOCK",
                            "llm_context_allowed": False,
                            "coverage_incomplete": fast_cov_inc,
                            "fail_closed_triggered": False,
                        },
                    )
                )
            else:
                outputs.append(
                    self._fuse_prediction(
                        raw_text=raw_text,
                        p1=p1,
                        p2=p2_map[idx],
                        meta_clf=meta_clf,
                        latency_ms=per_item_ms,
                    )
                )
        return outputs
