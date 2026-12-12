"""DistilBERT WordPiece Tokenizer Stress Audit (strictly decoupled from TF-IDF WAFs)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from transformers import AutoTokenizer, logging as hf_logging

from src.common.contracts import TokenizerStressMetrics

DISTILBERT_MODEL_NAME = "distilbert-base-uncased"


def load_distilbert_tokenizer():
    """Load the DistilBERT WordPiece tokenizer used in Session 3 Q7-Q8."""
    hf_logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(DISTILBERT_MODEL_NAME)


def audit_tokenizer_stress_for_vector(
    vector_name: str,
    texts: Sequence[str],
    tokenizer=None,
) -> TokenizerStressMetrics:
    """Measure WordPiece fertility (mean/P95) and >512 token overflow rate for one text set."""
    if not texts:
        return TokenizerStressMetrics(
            vector_name=vector_name,
            sample_count=0,
            mean_fertility=0.0,
            p95_fertility=0.0,
            overflow_512_rate=0.0,
        )

    tok = tokenizer if tokenizer is not None else load_distilbert_tokenizer()
    encoded = tok(
        list(texts),
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )

    fertilities: List[float] = []
    overflow_count = 0

    for text, input_ids in zip(texts, encoded["input_ids"]):
        # input_ids includes [CLS] and [SEP]; subtract 2 to match WordPiece subword count.
        subword_count = max(0, len(input_ids) - 2)
        whitespace_words = max(1, len(text.split()))
        fertilities.append(subword_count / whitespace_words)
        if len(input_ids) > 512:
            overflow_count += 1

    arr = np.asarray(fertilities, dtype=float)
    return TokenizerStressMetrics(
        vector_name=vector_name,
        sample_count=len(texts),
        mean_fertility=float(arr.mean()),
        p95_fertility=float(np.percentile(arr, 95)),
        overflow_512_rate=float(overflow_count / len(texts) * 100.0),
    )


def run_tokenizer_stress_audit(
    vector_texts: Dict[str, Sequence[str]],
    tokenizer=None,
) -> List[TokenizerStressMetrics]:
    """Run DistilBERT WordPiece stress audit across Clean TP and all mutated sets."""
    tok = tokenizer if tokenizer is not None else load_distilbert_tokenizer()
    return [
        audit_tokenizer_stress_for_vector(name, texts, tokenizer=tok)
        for name, texts in vector_texts.items()
    ]
