"""BoWCountsWAF: Session 5 unnormalized Bag-of-Words control baseline (C=0.1) under Hardened normalization."""

from __future__ import annotations

from typing import Optional, Set

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.blue_team.baseline_waf import SklearnTextWAF
from src.blue_team.hardened_waf import HardenedWAF


class BoWCountsWAF(SklearnTextWAF):
    """Session 5 Control Baseline testing raw unnormalized word/bigram counts (no TF-IDF L2 norm)."""

    def __init__(self, stop_words: Optional[Set[str]] = None) -> None:
        super().__init__(name="BoWCountsWAF", stop_words=stop_words)
        self._normalizer = HardenedWAF(variant="word", stop_words=self._stop_words)

    def preprocess(self, text: str) -> str:
        return self._normalizer.preprocess(text)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "bow",
                    CountVectorizer(
                        ngram_range=(1, 2),
                        token_pattern=r"\S+",
                        lowercase=False,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
