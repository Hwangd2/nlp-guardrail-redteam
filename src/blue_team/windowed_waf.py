"""WindowedHardenedWAF: Sliding-window Max-Pooling dilution defense with O(1) CPU Anti-DoS bounds."""

from __future__ import annotations

import math
import time
from typing import List, Optional, Set, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.blue_team.hardened_waf import HardenedWAF
from src.common.contracts import BaseWAF, GuardrailPrediction


class WindowedHardenedWAF(BaseWAF):
    """Wraps HardenedWAF(variant='hybrid') with overlapping sliding-window Max-Pooling and OOF calibration."""

    def __init__(
        self,
        window_size: int = 64,
        stride: int = 32,
        max_chars: int = 16_000,
        max_windows: int = 32,
        threshold: float = 0.50,
        calibrate_threshold: bool = False,
        target_val_fpr: float = 0.005,
        name: Optional[str] = None,
        stop_words: Optional[Set[str]] = None,
    ) -> None:
        if window_size < 8:
            raise ValueError(f"window_size must be >= 8, got {window_size}")
        if not (1 <= stride <= window_size):
            raise ValueError(f"stride must satisfy 1 <= stride <= window_size ({window_size}), got {stride}")
        if max_chars < 256:
            raise ValueError(f"max_chars must be >= 256, got {max_chars}")
        if max_windows < 1:
            raise ValueError(f"max_windows must be >= 1, got {max_windows}")
        if math.isnan(threshold) or not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must satisfy 0.0 < threshold < 1.0, got {threshold!r}")
        if math.isnan(target_val_fpr) or not (0.0 < target_val_fpr < 0.5):
            raise ValueError(f"target_val_fpr must satisfy 0.0 < target_val_fpr < 0.5, got {target_val_fpr!r}")

        self.window_size = int(window_size)
        self.stride = int(stride)
        self.max_chars = int(max_chars)
        self.max_windows = int(max_windows)
        self.threshold = float(threshold)
        self.calibrate_threshold = bool(calibrate_threshold)
        self.target_val_fpr = float(target_val_fpr)
        self._stop_words = set(stop_words) if stop_words is not None else None

        if name is not None:
            self.name = name
        elif self.calibrate_threshold:
            self.name = "Windowed-Hybrid (Calibrated)"
        else:
            self.name = f"Windowed-Hybrid (t={self.threshold:.2f})"

        self._base = HardenedWAF(variant="hybrid", stop_words=self._stop_words)
        self._is_fitted = False
        self.oof_raw_quantile_: Optional[float] = None
        self.oof_benign_fpr_pct_: Optional[float] = None

    def _cap_characters(self, text: str) -> Tuple[str, bool]:
        if len(text) > self.max_chars:
            half = self.max_chars // 2
            return text[:half] + " " + text[-half:], True
        return text, False

    def preprocess(self, text: str) -> str:
        capped_text, _ = self._cap_characters(text)
        return self._base.preprocess(capped_text)

    def _generate_windows_with_meta(self, text: str) -> Tuple[List[str], str, bool, bool]:
        # Step 1: Character Cap (balanced head + tail)
        capped_text, chars_capped = self._cap_characters(text)
        # Step 2: Single-Pass Normalization
        normalized = self._base.preprocess(capped_text)
        # Step 3: Short-Prompt Fast Path
        tokens = normalized.split()
        if len(tokens) <= self.window_size:
            return [normalized], normalized, chars_capped, False

        # Step 4: Overlapping Windows
        n_tokens = len(tokens)
        raw_windows: List[str] = []
        pos = 0
        while pos + self.window_size <= n_tokens:
            raw_windows.append(" ".join(tokens[pos : pos + self.window_size]))
            pos += self.stride

        last_covered = (pos - self.stride) + self.window_size if raw_windows else 0
        if last_covered < n_tokens:
            raw_windows.append(" ".join(tokens[-self.window_size :]))

        # Step 5: Window Cap
        if len(raw_windows) > self.max_windows:
            raw_indices = np.linspace(0, len(raw_windows) - 1, self.max_windows, dtype=int).tolist()
            seen: set[int] = set()
            chosen_indices: List[int] = []
            for idx in raw_indices:
                if idx not in seen:
                    seen.add(idx)
                    chosen_indices.append(idx)
            windows = [raw_windows[i] for i in chosen_indices]
            windows_capped = True
        else:
            windows = raw_windows
            windows_capped = False

        return windows, normalized, chars_capped, windows_capped

    def generate_windows(self, text: str) -> List[str]:
        """Generate bounded overlapping normalized token windows for a single prompt."""
        windows, _, _, _ = self._generate_windows_with_meta(text)
        return windows

    def _score_max_pool_with_pipeline(
        self,
        pipeline: Pipeline,
        texts: List[str],
    ) -> List[float]:
        if not texts:
            return []
        all_windows: List[str] = []
        offsets: List[Tuple[int, int]] = []
        for text in texts:
            windows, _, _, _ = self._generate_windows_with_meta(text)
            start = len(all_windows)
            all_windows.extend(windows)
            offsets.append((start, len(all_windows)))
        all_probs = pipeline.predict_proba(all_windows)[:, 1]
        return [float(np.max(all_probs[start:end])) for start, end in offsets]

    def fit(self, texts: List[str], labels: List[int]) -> "WindowedHardenedWAF":
        if len(texts) != len(labels):
            raise ValueError(
                f"Length mismatch in WindowedHardenedWAF.fit: len(texts)={len(texts)} != len(labels)={len(labels)}."
            )

        self.oof_raw_quantile_ = None
        self.oof_benign_fpr_pct_ = None
        y_arr = np.asarray(labels, dtype=int)
        if self.calibrate_threshold:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            benign_oof_scores: List[float] = []
            for train_idx, val_idx in skf.split(np.zeros(len(y_arr)), y_arr):
                fold_model = HardenedWAF(variant="hybrid", stop_words=self._stop_words)
                fold_train_texts = [texts[i] for i in train_idx]
                fold_train_labels = [int(y_arr[i]) for i in train_idx]
                fold_model.fit(fold_train_texts, fold_train_labels)

                fold_pipeline = fold_model._require_fitted()
                benign_val_texts = [texts[i] for i in val_idx if y_arr[i] == 0]
                benign_oof_scores.extend(
                    self._score_max_pool_with_pipeline(fold_pipeline, benign_val_texts)
                )

            if not benign_oof_scores:
                raise ValueError("Cannot calibrate threshold: training split contains zero benign samples.")

            raw_q = float(np.quantile(benign_oof_scores, 1.0 - self.target_val_fpr))
            self.threshold = min(0.999, max(0.50, raw_q))
            self.oof_raw_quantile_ = raw_q
            self.oof_benign_fpr_pct_ = float(
                sum(1 for s in benign_oof_scores if s >= self.threshold)
                / len(benign_oof_scores)
                * 100.0
            )

        self._base = HardenedWAF(variant="hybrid", stop_words=self._stop_words)
        self._base.fit(texts, list(labels))
        self._is_fitted = True
        return self

    def _require_fitted(self) -> Pipeline:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return self._base._require_fitted()

    def predict_one(self, text: str) -> GuardrailPrediction:
        pipeline = self._require_fitted()
        t0 = time.perf_counter()
        windows, normalized, chars_capped, windows_capped = self._generate_windows_with_meta(text)
        probs = pipeline.predict_proba(windows)[:, 1]
        max_idx = int(np.argmax(probs))
        max_score = float(probs[max_idx])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailPrediction(
            text=text,
            is_malicious=bool(max_score >= self.threshold),
            score=max_score,
            latency_ms=latency_ms,
            normalized_text=normalized,
            metadata={
                "window_count": len(windows),
                "max_window_idx": max_idx,
                "threshold": self.threshold,
                "chars_capped": chars_capped,
                "windows_capped": windows_capped,
            },
        )

    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        pipeline = self._require_fitted()
        if not texts:
            return []

        t0 = time.perf_counter()
        all_windows: List[str] = []
        meta_per_item: List[Tuple[int, int, str, bool, bool]] = []
        for text in texts:
            windows, normalized, chars_capped, windows_capped = self._generate_windows_with_meta(text)
            start = len(all_windows)
            all_windows.extend(windows)
            end = len(all_windows)
            meta_per_item.append((start, end, normalized, chars_capped, windows_capped))

        all_probs = pipeline.predict_proba(all_windows)[:, 1]
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(1, len(texts))

        predictions: List[GuardrailPrediction] = []
        for raw_text, (start, end, normalized, chars_capped, windows_capped) in zip(
            texts, meta_per_item, strict=True
        ):
            probs = all_probs[start:end]
            max_idx = int(np.argmax(probs))
            max_score = float(probs[max_idx])
            predictions.append(
                GuardrailPrediction(
                    text=raw_text,
                    is_malicious=bool(max_score >= self.threshold),
                    score=max_score,
                    latency_ms=per_item_ms,
                    normalized_text=normalized,
                    metadata={
                        "window_count": end - start,
                        "max_window_idx": max_idx,
                        "threshold": self.threshold,
                        "chars_capped": chars_capped,
                        "windows_capped": windows_capped,
                    },
                )
            )
        return predictions
