"""Shared I/O contracts for Phase 1-4 guardrail, red-team, and audit modules."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class GuardrailPrediction:
    """Prediction output produced by every WAF classifier."""

    text: str
    is_malicious: bool
    score: float  # Probability P(malicious) in [0.0, 1.0]
    latency_ms: float
    normalized_text: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class MutationRecord:
    """Result of applying a deterministic red-team mutator and survivability gate."""

    sample_id: str
    vector_name: str  # homoglyph | zw_delimiter | html_split | leetspeak | tfidf_dilution
    original_text: str
    mutated_text: str
    survivability_passed: bool
    survivability_score: float  # SequenceMatcher ratio (v1-4) or 1.0/0.0 containment (v5)
    survivability_method: str  # canonical_decode | exact_containment


@dataclass
class TokenizerStressMetrics:
    """DistilBERT WordPiece fertility and length-overflow audit metrics."""

    vector_name: str
    sample_count: int
    mean_fertility: float  # subword_tokens / max(1, whitespace_words)
    p95_fertility: float
    overflow_512_rate: float  # % of samples with len(input_ids) > 512


class BaseWAF(ABC):
    """Abstract interface implemented by BaselineWAF and HardenedWAF."""

    @abstractmethod
    def fit(self, texts: List[str], labels: List[int]) -> "BaseWAF":
        """Train the WAF classifier on training texts and binary labels (0/1)."""

    @abstractmethod
    def predict_one(self, text: str) -> GuardrailPrediction:
        """Classify a single input prompt and return structured prediction metadata."""

    @abstractmethod
    def predict_batch(self, texts: List[str]) -> List[GuardrailPrediction]:
        """Classify a sequence of prompts in order."""

    @abstractmethod
    def preprocess(self, text: str) -> str:
        """Normalize raw input text prior to feature extraction."""
