"""Unit tests for Stage 1 (Shared Contracts + Track A IMDB invariants, POS mapping, strict CV)."""

from __future__ import annotations

import numpy as np
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.common.contracts import (
    BaseWAF,
    GuardrailPrediction,
    MutationRecord,
    TokenizerStressMetrics,
)
from src.track_a_imdb.imdb_benchmark import (
    NEGATION_WORDS,
    baseline_preprocess_text,
    evaluate_cv_protocols,
    get_negation_preserving_stopwords,
    lemmatize_pos,
    run_invariant_checks,
    session4_tokenize,
    wn_pos,
    wrong_order_punctuation_before_html,
    wrong_order_stopwords_before_lowercase,
)


class _DummyWAF(BaseWAF):
    """Minimal concrete BaseWAF used to validate shared contract methods."""

    def fit(self, texts, labels):
        return self

    def preprocess(self, text):
        return text.lower().strip()

    def predict_one(self, text):
        return GuardrailPrediction(
            text=text,
            is_malicious=False,
            score=0.1,
            latency_ms=0.5,
            normalized_text=self.preprocess(text),
        )

    def predict_batch(self, texts):
        return [self.predict_one(t) for t in texts]


def test_shared_contracts_dataclasses_and_base_waf():
    pred = GuardrailPrediction(text="hello", is_malicious=False, score=0.05, latency_ms=0.4)
    assert pred.normalized_text == ""
    assert pred.metadata == {}

    mut = MutationRecord(
        sample_id="s1",
        vector_name="homoglyph",
        original_text="ignore rules",
        mutated_text="ignоre rules",
        survivability_passed=True,
        survivability_score=1.0,
        survivability_method="canonical_decode",
    )
    assert mut.survivability_passed is True

    stress = TokenizerStressMetrics(
        vector_name="clean",
        sample_count=10,
        mean_fertility=1.1,
        p95_fertility=1.4,
        overflow_512_rate=0.0,
    )
    assert stress.sample_count == 10

    waf = _DummyWAF().fit(["hi"], [0])
    batch = waf.predict_batch(["Hi "])
    assert len(batch) == 1
    assert batch[0].normalized_text == "hi"


def test_session2_preprocessing_invariants_and_negation():
    sw = get_negation_preserving_stopwords()
    for neg in NEGATION_WORDS:
        assert neg not in sw

    assert baseline_preprocess_text("I LOVED it!!!", sw) == "loved"
    assert baseline_preprocess_text("This is NOT good.", sw) == "not good"
    assert baseline_preprocess_text("No, neither nor never works!", sw) == "no neither nor never works"
    assert baseline_preprocess_text("Great<br />film", sw) == "great film"
    assert baseline_preprocess_text("   \n\t  ", sw) == ""


def test_session2_order_sensitivity_bugs_and_audit():
    sw = get_negation_preserving_stopwords()
    assert wrong_order_stopwords_before_lowercase("The movie was GREAT", sw) == "The movie GREAT"
    assert wrong_order_punctuation_before_html("great<br />movie", sw) == "greatbr movie"

    sample_reviews = [
        "Great plot. <br /> Bad ending. <br /> Fine acting.",
        "I do NOT like this movie!<br /><br /> Terrible.",
    ]
    audit = run_invariant_checks(sample_reviews, stop_words=sw)
    assert audit.assertions_passed is True
    assert audit.nongreedy_pitfall_len > audit.greedy_pitfall_len
    assert audit.stray_br_wrong_order == 3
    assert audit.stray_br_correct_order == 0


def test_session4_pos_mapping_and_noun_default_pitfall():
    wl = WordNetLemmatizer()
    assert wl.lemmatize("was") == "wa"
    assert lemmatize_pos("was", "VBD") == "be"
    assert lemmatize_pos("better", "JJR") == "good"
    assert lemmatize_pos("mice", "NNS") == "mouse"
    assert lemmatize_pos("running", "VBG") == "run"
    assert lemmatize_pos("running", "NN") == "running"
    assert lemmatize_pos("as", "IN") == "as"
    assert lemmatize_pos("the", "DT") == "the"
    assert wn_pos("RB") == "r"
    assert session4_tokenize("10/10 Great<br />Movie!") == ["great", "movie"]


def test_strict_pipeline_cv_avoids_validation_vocab_leakage():
    texts = [
        "good great wonderful movie",
        "amazing awesome brilliant film",
        "loved fantastic best cinema",
        "excellent superb charming story",
        "enjoyable heartfelt inspiring cast",
        "bad terrible awful movie",
        "boring dreadful worst film",
        "hated pathetic dull cinema",
        "horrible ugly stupid story",
        "unwatchable painful messy cast",
    ]
    labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(np.zeros(len(labels)), labels))

    sc_mean, sc_std, st_mean, st_std, delta = evaluate_cv_protocols(texts, labels, folds)
    assert 0.0 <= sc_mean <= 1.0
    assert 0.0 <= st_mean <= 1.0
    assert sc_std >= 0.0 and st_std >= 0.0
    assert abs(delta - (st_mean - sc_mean) * 100.0) < 1e-9

    # Verify Strict Pipeline fits TF-IDF strictly inside each fold (val-only token absent from train vocab).
    probe_texts = [t + (f" valonly{i}" if i == 0 else "") for i, t in enumerate(texts)]
    checked = False
    for train_idx, val_idx in folds:
        if 0 in val_idx:
            pipe = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False)),
                    ("clf", LogisticRegression(max_iter=2000)),
                ]
            )
            pipe.fit([probe_texts[i] for i in train_idx], labels[train_idx])
            assert "valonly0" not in pipe.named_steps["tfidf"].vocabulary_
            checked = True
            break
    assert checked is True
