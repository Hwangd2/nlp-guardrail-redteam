"""BaselineWAF: Faithful Lab Session 2 preprocessing + Session 4 TF-IDF/LogReg classifier."""

from __future__ import annotations

import re
import time
from typing import List, Optional, Sequence, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common.contracts import BaseWAF, GuardrailPrediction
from src.track_a_imdb.imdb_benchmark import (
    baseline_preprocess_text,
    get_negation_preserving_stopwords,
)

_S4_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")


class SklearnTextWAF(BaseWAF):
    """Shared training and single/batch prediction machinery for Classic-NLP WAFs."""

    def __init__(self, name: str, stop_words: Optional[Set[str]] = None) -> None:
        self.name = name
        self._stop_words: Set[str] = (
            set(stop_words) if stop_words is not None else get_negation_preserving_stopwords()
        )
        self._pipeline: Optional[Pipeline] = None

    def _build_pipeline(self) -> Pipeline:
        raise NotImplementedError

    def fit(self, texts: List[str], labels: List[int]) -> "SklearnTextWAF":
        processed = [self.preprocess(t) for t in texts]
        pipeline = self._build_pipeline()
        pipeline.fit(processed, list(labels))
        self._pipeline = pipeline
        return self

    def _require_fitted(self) -> Pipeline:
        if self._pipeline is None:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return self._pipeline

    def predict_one(self, text: str) -> GuardrailPrediction:
        pipeline = self._require_fitted()
        t0 = time.perf_counter()
        normalized = self.preprocess(text)
        prob_malicious = float(pipeline.predict_proba([normalized])[0, 1])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailPrediction(
            text=text,
            is_malicious=bool(prob_malicious >= 0.5),
            score=prob_malicious,
            latency_ms=latency_ms,
            normalized_text=normalized,
            metadata={"model": self.name},
        )

    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        pipeline = self._require_fitted()
        t0 = time.perf_counter()
        normalized_list = [self.preprocess(t) for t in texts]
        probs = pipeline.predict_proba(normalized_list)[:, 1]
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(1, len(texts))

        return [
            GuardrailPrediction(
                text=raw,
                is_malicious=bool(float(prob) >= 0.5),
                score=float(prob),
                latency_ms=per_item_ms,
                normalized_text=norm,
                metadata={"model": self.name},
            )
            for raw, norm, prob in zip(texts, normalized_list, probs)
        ]


class BaselineWAF(SklearnTextWAF):
    """Faithful Session 2 preprocess_text + Session 4 alpha token extractor + TF-IDF/LogReg."""

    def __init__(self, stop_words: Optional[Set[str]] = None) -> None:
        super().__init__(name="BaselineWAF", stop_words=stop_words)

    def preprocess(self, text: str) -> str:
        s2_cleaned = baseline_preprocess_text(text, stop_words=self._stop_words)
        alpha_tokens = _S4_ALPHA_TOKEN_RE.findall(s2_cleaned)
        return " ".join(alpha_tokens)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
