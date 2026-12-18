"""Track A Extension (Sessions 5-6): Tweets BoW Sparsity Audit & IMDB TF-IDF Regularization/Ablation."""

from __future__ import annotations

import argparse
import gc
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold

from src.track_a_imdb.imdb_benchmark import load_imdb_dataset

TOY_CORPUS: Tuple[str, ...] = (
    "great movie great acting",
    "boring movie bad acting",
    "great story great cast",
    "bad movie bad plot",
)

C_GRID: Tuple[float, ...] = (0.01, 0.03, 0.1, 1.0, 10.0, 100.0)

_HTML_TAG_RE = re.compile(r"<.*?>")
_URL_RE = re.compile(r"http\S+")
_MENTION_RE = re.compile(r"@\w+")
_NON_LOWER_ALPHA_WS_RE = re.compile(r"[^a-z\s]")
_MULTI_WS_RE = re.compile(r"\s+")


@dataclass
class TweetBoWSettingResult:
    """Sparsity, memory, and zero-vector blindness metrics for one CountVectorizer setting."""

    setting: str
    vocab_size: int
    n_rows: int
    nnz: int
    sparsity_pct: float
    dense_memory_mb: float
    sparse_csr_memory_mb: float
    zero_vector_rows: int
    zero_vector_rate_pct: float


@dataclass
class TweetCorpusAuditResult:
    """Full Session 5 audit output on data/Tweets.csv (14,640 rows)."""

    row_count: int
    col_count: int
    settings: List[TweetBoWSettingResult]
    top10_terms: List[Tuple[str, int, int]]
    raw_amp_rows: int
    raw_amp_occurrences: int
    amp_token_rows: int
    amp_token_occurrences: int
    amp_token_rank: int
    glued_amp_rows: int


@dataclass
class IMDBTfidfDiagnostics:
    """Session 6 Q2/Q3/Q5 sparse storage and IDF distribution diagnostics on IMDB."""

    n_rows: int
    vocab_size: int
    nnz: int
    density_pct: float
    sparsity_pct: float
    dense_float64_gb: float
    sparse_csr_mb: float
    min_idf: float
    min_idf_term: str
    max_idf: float
    df_eq_1_count: int
    df_eq_1_pct: float
    terms_df_ge_half_n: List[Tuple[str, int, float]]
    top6_mean_tfidf: List[Tuple[str, float, float, int]]


@dataclass
class RepresentationGridRow:
    """5-fold CV results across the 6-point regularization C grid for one text representation."""

    representation: str
    fold_scores_by_c: Dict[float, List[float]]
    mean_by_c: Dict[float, float]
    std_by_c: Dict[float, float]
    best_c: float
    best_mean: float
    best_std: float
    convergence_warnings_by_c: Dict[float, int]


@dataclass
class ParameterAblationRow:
    """Session 6 Q8 parameter ablation & global-fit vs strict-pipeline leakage check."""

    setting: str
    full_corpus_features: int
    strict_mean: float
    strict_std: float
    delta_vs_default_pts: float
    global_mean: float
    global_std: float
    leakage_delta_pts: float
    convergence_warnings: int


def preprocess_s5_tweet(text: str) -> str:
    """Exact Session 5 Q9 tweet preprocessor (fixing PDF OCR typo \\s+ -> ' ')."""
    cleaned = str(text).lower()
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = _NON_LOWER_ALPHA_WS_RE.sub("", cleaned)
    return _MULTI_WS_RE.sub(" ", cleaned).strip()


def run_s5_toy_invariants() -> bool:
    """Programmatically verify Session 5 Q1-Q8 CountVectorizer invariants on the 4-doc toy corpus."""
    toy = list(TOY_CORPUS)

    # 1. Manual token counts == CountVectorizer().fit_transform(toy).toarray()
    vocab = sorted({w for doc in toy for w in doc.split() if len(w) >= 2})
    word_to_idx = {w: idx for idx, w in enumerate(vocab)}
    manual = np.zeros((len(toy), len(vocab)), dtype=np.int64)
    for row_idx, doc in enumerate(toy):
        for w in doc.split():
            if w in word_to_idx:
                manual[row_idx, word_to_idx[w]] += 1

    cv = CountVectorizer()
    mat = cv.fit_transform(toy).toarray()
    assert list(cv.get_feature_names_out()) == vocab
    assert np.array_equal(manual, mat)

    # 2. Single-character token "i" dropped by default CountVectorizer token_pattern r"(?u)\b\w\w+\b"
    cv_single = CountVectorizer().fit(["i love this movie", "a great film"])
    assert "i" not in cv_single.vocabulary_
    assert "a" not in cv_single.vocabulary_

    # 3. Order blindness
    ord_mat = CountVectorizer().fit_transform(["dog bites man", "man bites dog"]).toarray()
    assert np.array_equal(ord_mat[0], ord_mat[1])

    # 4. OOV blindness ("robot" silently ignored)
    oov_vec = cv.transform(["great robot"])
    assert "robot" not in cv.vocabulary_
    assert oov_vec.nnz == 1
    assert np.array_equal(oov_vec.toarray(), cv.transform(["great"]).toarray())

    # 5. Parameter checks: stop_words="english", binary=True, ngram_range=(1, 2), max_features=2
    cv_sw = CountVectorizer(stop_words="english").fit(["this is a great movie and story"])
    assert "this" not in cv_sw.vocabulary_ and "and" not in cv_sw.vocabulary_
    assert "great" in cv_sw.vocabulary_

    bin_mat = CountVectorizer(binary=True).fit_transform(toy).toarray()
    assert int(mat.max()) == 2 and int(bin_mat.max()) == 1
    assert np.array_equal(bin_mat, (manual > 0).astype(np.int64))

    cv_bi = CountVectorizer(ngram_range=(1, 2)).fit(toy)
    assert "great movie" in cv_bi.vocabulary_

    mat_top2 = CountVectorizer(max_features=2).fit_transform(toy)
    assert mat_top2.shape == (4, 2)

    return True


def run_s6_toy_invariants() -> bool:
    """Programmatically verify Session 6 Q1/Q3/Q4 TF-IDF math invariants on the 4-doc toy corpus."""
    toy = list(TOY_CORPUS)
    counts = CountVectorizer().fit_transform(toy).toarray().astype(np.float64)
    n_docs = float(counts.shape[0])
    df = (counts > 0).sum(axis=0).astype(np.float64)

    # 1. Smoothed IDF: ln((1 + N) / (1 + df)) + 1
    manual_idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    tv = TfidfVectorizer()
    tfidf_sparse = tv.fit_transform(toy)
    assert np.allclose(manual_idf, tv.idf_, atol=1e-12)

    # 2. Manual L2-normalized TF-IDF & unit row norms
    raw_tfidf = counts * manual_idf
    norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
    manual_tfidf = raw_tfidf / norms
    tfidf_dense = tfidf_sparse.toarray()
    assert np.allclose(manual_tfidf, tfidf_dense, atol=1e-12)
    assert np.allclose(np.linalg.norm(tfidf_dense, axis=1), np.ones(len(toy)), atol=1e-12)

    # 3. Dot product T @ T.T equals cosine_similarity(T)
    gram = (tfidf_sparse @ tfidf_sparse.T).toarray()
    cos = cosine_similarity(tfidf_sparse)
    assert np.allclose(gram, cos, atol=1e-12)

    # 4. Manual sublinear TF: (1 + ln(count)) * idf with L2 norm
    sub_tf = np.where(counts > 0, 1.0 + np.log(np.maximum(counts, 1.0)), 0.0)
    sub_raw = sub_tf * manual_idf
    manual_sub_tfidf = sub_raw / np.linalg.norm(sub_raw, axis=1, keepdims=True)
    tv_sub = TfidfVectorizer(sublinear_tf=True).fit_transform(toy).toarray()
    assert np.allclose(manual_sub_tfidf, tv_sub, atol=1e-12)

    # 5. OOV zero vector with zero NaNs
    oov_sparse = tv.transform(["xyzunknown"])
    assert oov_sparse.nnz == 0
    assert not np.isnan(oov_sparse.toarray()).any()

    return True


def _evaluate_tweet_bow_setting(
    setting_label: str,
    vectorizer: CountVectorizer,
    clean_texts: Sequence[str],
) -> Tuple[TweetBoWSettingResult, CountVectorizer, object]:
    mat = vectorizer.fit_transform(clean_texts)
    n_rows, n_cols = mat.shape
    nnz = int(mat.nnz)
    total_cells = n_rows * n_cols
    sparsity_pct = (1.0 - (nnz / max(1, total_cells))) * 100.0
    dense_mb = (total_cells * mat.dtype.itemsize) / (1024.0 ** 2)
    sparse_mb = (mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes) / (1024.0 ** 2)
    row_nnz = np.diff(mat.indptr)
    zero_rows = int(np.sum(row_nnz == 0))
    zero_rate_pct = (zero_rows / max(1, n_rows)) * 100.0

    result = TweetBoWSettingResult(
        setting=setting_label,
        vocab_size=int(n_cols),
        n_rows=int(n_rows),
        nnz=nnz,
        sparsity_pct=float(sparsity_pct),
        dense_memory_mb=float(dense_mb),
        sparse_csr_memory_mb=float(sparse_mb),
        zero_vector_rows=zero_rows,
        zero_vector_rate_pct=float(zero_rate_pct),
    )
    return result, vectorizer, mat


def audit_tweets_bow(data_dir: Path = Path("data")) -> TweetCorpusAuditResult:
    """Run Session 5 Q9-Q10 BoW sparsity, vocabulary-pruning blindness, and &amp; audit on Tweets.csv."""
    tweets_path = data_dir / "Tweets.csv"
    if not tweets_path.exists():
        print(
            f"[ERROR] Missing required dataset: {tweets_path}\n"
            "Please place the 14,640-row 'Tweets.csv' (columns including 'text', 'airline_sentiment') "
            f"under '{data_dir}/' and re-run.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    df = pd.read_csv(tweets_path)
    required_cols = {"text", "airline_sentiment"}
    if not required_cols.issubset(df.columns):
        print(
            f"[ERROR] {tweets_path} must contain columns {sorted(required_cols)}, "
            f"found {list(df.columns)}.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    assert df.shape[0] == 14640, f"Expected 14,640 rows in Tweets.csv, got {df.shape[0]}"

    raw_texts = df["text"].astype(str).tolist()
    # Condition 2 Locked Single Pipeline: ALWAYS pre-clean into clean_texts FIRST.
    clean_texts = [preprocess_s5_tweet(t) for t in raw_texts]

    res_full, cv_full, mat_full = _evaluate_tweet_bow_setting(
        "Full Vocabulary (`CountVectorizer()`)",
        CountVectorizer(),
        clean_texts,
    )
    # Single-letter tokens ("i", "a") MUST be dropped by default CountVectorizer token_pattern.
    assert "i" not in cv_full.vocabulary_ and "a" not in cv_full.vocabulary_

    res_top100, _, _ = _evaluate_tweet_bow_setting(
        "`max_features=100`",
        CountVectorizer(max_features=100),
        clean_texts,
    )
    res_top100_sw, _, _ = _evaluate_tweet_bow_setting(
        "`max_features=100, stop_words='english'`",
        CountVectorizer(max_features=100, stop_words="english"),
        clean_texts,
    )

    vocab = cv_full.get_feature_names_out()
    term_totals = np.asarray(mat_full.sum(axis=0)).ravel()
    doc_freqs = np.bincount(mat_full.indices, minlength=mat_full.shape[1])
    order = np.argsort(-term_totals, kind="mergesort")

    top10_terms: List[Tuple[str, int, int]] = [
        (str(vocab[idx]), int(term_totals[idx]), int(doc_freqs[idx]))
        for idx in order[:10]
    ]

    raw_amp_rows = sum(1 for t in raw_texts if "&amp;" in t)
    raw_amp_occurrences = sum(t.count("&amp;") for t in raw_texts)

    amp_idx = int(cv_full.vocabulary_["amp"])
    amp_token_rows = int(doc_freqs[amp_idx])
    amp_token_occurrences = int(term_totals[amp_idx])
    amp_token_rank = int(np.where(order == amp_idx)[0][0]) + 1
    glued_amp_rows = raw_amp_rows - amp_token_rows

    return TweetCorpusAuditResult(
        row_count=int(df.shape[0]),
        col_count=int(df.shape[1]),
        settings=[res_full, res_top100, res_top100_sw],
        top10_terms=top10_terms,
        raw_amp_rows=raw_amp_rows,
        raw_amp_occurrences=raw_amp_occurrences,
        amp_token_rows=amp_token_rows,
        amp_token_occurrences=amp_token_occurrences,
        amp_token_rank=amp_token_rank,
        glued_amp_rows=glued_amp_rows,
    )


def audit_imdb_tfidf_diagnostics(clean_imdb: Sequence[str]) -> IMDBTfidfDiagnostics:
    """Compute Session 6 Q2/Q3/Q5 sparse storage and IDF distribution diagnostics on IMDB."""
    tv = TfidfVectorizer()
    mat = tv.fit_transform(clean_imdb)
    n_rows, n_cols = mat.shape
    nnz = int(mat.nnz)
    total_cells = n_rows * n_cols
    density_pct = (nnz / max(1, total_cells)) * 100.0
    sparsity_pct = 100.0 - density_pct
    dense_gb = (total_cells * 8) / (1024.0 ** 3)
    sparse_mb = (mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes) / (1024.0 ** 2)

    vocab = tv.get_feature_names_out()
    idf = tv.idf_
    min_idx = int(np.argmin(idf))
    min_idf = float(idf[min_idx])
    min_idf_term = str(vocab[min_idx])
    max_idf = float(np.max(idf))

    df_counts = np.bincount(mat.indices, minlength=n_cols)
    df_eq_1_count = int(np.sum(df_counts == 1))
    df_eq_1_pct = (df_eq_1_count / max(1, n_cols)) * 100.0

    half_n = 0.5 * n_rows
    high_df_indices = np.where(df_counts >= half_n)[0]
    high_df_order = high_df_indices[np.argsort(-df_counts[high_df_indices], kind="mergesort")]
    terms_df_ge_half_n = [
        (str(vocab[i]), int(df_counts[i]), float(idf[i]))
        for i in high_df_order
    ]

    mean_tfidf = np.asarray(mat.mean(axis=0)).ravel()
    top6_idx = np.argsort(-mean_tfidf, kind="mergesort")[:6]
    top6_mean_tfidf = [
        (str(vocab[i]), float(mean_tfidf[i]), float(idf[i]), int(df_counts[i]))
        for i in top6_idx
    ]

    del mat, tv
    gc.collect()

    return IMDBTfidfDiagnostics(
        n_rows=int(n_rows),
        vocab_size=int(n_cols),
        nnz=nnz,
        density_pct=float(density_pct),
        sparsity_pct=float(sparsity_pct),
        dense_float64_gb=float(dense_gb),
        sparse_csr_mb=float(sparse_mb),
        min_idf=min_idf,
        min_idf_term=min_idf_term,
        max_idf=max_idf,
        df_eq_1_count=df_eq_1_count,
        df_eq_1_pct=float(df_eq_1_pct),
        terms_df_ge_half_n=terms_df_ge_half_n,
        top6_mean_tfidf=top6_mean_tfidf,
    )


def _fit_score_with_logged_convergence(
    clf: LogisticRegression,
    x_train,
    y_train: np.ndarray,
    x_val,
    y_val: np.ndarray,
    context_label: str,
) -> Tuple[float, int]:
    """Fit LogisticRegression while logging (never silently suppressing) any ConvergenceWarning."""
    warn_count = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x_train, y_train)
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            warn_count += 1
            print(f"[ConvergenceWarning] {context_label}: {w.message}")
    acc = float(clf.score(x_val, y_val))
    return acc, warn_count


def run_s6_representation_c_grid(
    clean_imdb: Sequence[str],
    labels: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> List[RepresentationGridRow]:
    """Execute S6 Q7 4x6 representation x C grid sequentially with strict per-fold memory release."""
    representations: List[Tuple[str, Callable[[], object]]] = [
        ("Counts", lambda: CountVectorizer()),
        ("Binary counts", lambda: CountVectorizer(binary=True)),
        ("TF-IDF", lambda: TfidfVectorizer()),
        ("TF-IDF, sublinear", lambda: TfidfVectorizer(sublinear_tf=True)),
    ]

    grid_rows: List[RepresentationGridRow] = []
    for rep_name, vec_factory in representations:
        print(f"[Track A S6-Q7] Evaluating representation '{rep_name}' across 5 folds x 6 C values...")
        fold_scores_by_c: Dict[float, List[float]] = {c: [] for c in C_GRID}
        warnings_by_c: Dict[float, int] = {c: 0 for c in C_GRID}

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            vec = vec_factory()
            x_train_fold = vec.fit_transform([clean_imdb[i] for i in train_idx])
            x_val_fold = vec.transform([clean_imdb[i] for i in val_idx])
            y_train_fold = labels[train_idx]
            y_val_fold = labels[val_idx]

            for c in C_GRID:
                clf = LogisticRegression(C=c, solver="lbfgs", max_iter=5000)
                acc, w_cnt = _fit_score_with_logged_convergence(
                    clf,
                    x_train_fold,
                    y_train_fold,
                    x_val_fold,
                    y_val_fold,
                    context_label=f"{rep_name} | C={c} | fold={fold_idx}",
                )
                fold_scores_by_c[c].append(acc)
                warnings_by_c[c] += w_cnt
                del clf

            # Condition 3: explicitly release fold sparse matrices before next fold / representation.
            del x_train_fold, x_val_fold, vec
            gc.collect()

        mean_by_c = {c: float(np.mean(fold_scores_by_c[c])) for c in C_GRID}
        std_by_c = {c: float(np.std(fold_scores_by_c[c])) for c in C_GRID}
        best_c = max(C_GRID, key=lambda c: mean_by_c[c])
        grid_rows.append(
            RepresentationGridRow(
                representation=rep_name,
                fold_scores_by_c=fold_scores_by_c,
                mean_by_c=mean_by_c,
                std_by_c=std_by_c,
                best_c=best_c,
                best_mean=mean_by_c[best_c],
                best_std=std_by_c[best_c],
                convergence_warnings_by_c=warnings_by_c,
            )
        )
        gc.collect()

    return grid_rows


def run_s6_parameter_ablation(
    clean_imdb: Sequence[str],
    labels: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> List[ParameterAblationRow]:
    """Execute S6 Q8 TfidfVectorizer(sublinear_tf=True) + LogReg(C=10) parameter ablation & leakage check."""
    stop_keep_neg = sorted(ENGLISH_STOP_WORDS - {"not", "no", "nor", "never", "cannot"})
    settings: List[Tuple[str, Callable[[], TfidfVectorizer]]] = [
        ("`default`", lambda: TfidfVectorizer(sublinear_tf=True)),
        ("`stop_words='english'`", lambda: TfidfVectorizer(sublinear_tf=True, stop_words="english")),
        (
            "`stop_keep_neg`",
            lambda: TfidfVectorizer(sublinear_tf=True, stop_words=stop_keep_neg),
        ),
        ("`min_df=5`", lambda: TfidfVectorizer(sublinear_tf=True, min_df=5)),
        ("`max_df=0.5`", lambda: TfidfVectorizer(sublinear_tf=True, max_df=0.5)),
        (
            "`ngram_range=(1, 2), min_df=5`",
            lambda: TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=5),
        ),
    ]

    raw_results: List[Tuple[str, int, float, float, float, float, int]] = []
    for setting_name, vec_factory in settings:
        print(f"[Track A S6-Q8] Evaluating ablation setting {setting_name}...")
        warn_total = 0

        # Global-fit shortcut CV + full-corpus feature count
        vec_global = vec_factory()
        x_global = vec_global.fit_transform(clean_imdb)
        full_features = int(x_global.shape[1])
        global_scores: List[float] = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            clf_g = LogisticRegression(C=10.0, solver="lbfgs", max_iter=5000)
            acc_g, w_cnt = _fit_score_with_logged_convergence(
                clf_g,
                x_global[train_idx],
                labels[train_idx],
                x_global[val_idx],
                labels[val_idx],
                context_label=f"S6-Q8 Global {setting_name} | C=10 | fold={fold_idx}",
            )
            global_scores.append(acc_g)
            warn_total += w_cnt
            del clf_g
        del x_global, vec_global
        gc.collect()

        # Strict fold-isolated Pipeline CV
        strict_scores: List[float] = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            vec_fold = vec_factory()
            x_tr = vec_fold.fit_transform([clean_imdb[i] for i in train_idx])
            x_va = vec_fold.transform([clean_imdb[i] for i in val_idx])
            clf_s = LogisticRegression(C=10.0, solver="lbfgs", max_iter=5000)
            acc_s, w_cnt = _fit_score_with_logged_convergence(
                clf_s,
                x_tr,
                labels[train_idx],
                x_va,
                labels[val_idx],
                context_label=f"S6-Q8 Strict {setting_name} | C=10 | fold={fold_idx}",
            )
            strict_scores.append(acc_s)
            warn_total += w_cnt
            del x_tr, x_va, vec_fold, clf_s
            gc.collect()

        raw_results.append(
            (
                setting_name,
                full_features,
                float(np.mean(strict_scores)),
                float(np.std(strict_scores)),
                float(np.mean(global_scores)),
                float(np.std(global_scores)),
                warn_total,
            )
        )

    default_strict_mean = raw_results[0][2]
    ablation_rows: List[ParameterAblationRow] = []
    for (
        setting_name,
        full_features,
        st_mean,
        st_std,
        gl_mean,
        gl_std,
        warn_total,
    ) in raw_results:
        ablation_rows.append(
            ParameterAblationRow(
                setting=setting_name,
                full_corpus_features=full_features,
                strict_mean=st_mean,
                strict_std=st_std,
                delta_vs_default_pts=(st_mean - default_strict_mean) * 100.0,
                global_mean=gl_mean,
                global_std=gl_std,
                leakage_delta_pts=(st_mean - gl_mean) * 100.0,
                convergence_warnings=warn_total,
            )
        )
    return ablation_rows


def _paired_win_summary(
    row_a: RepresentationGridRow,
    row_b: RepresentationGridRow,
) -> Tuple[int, int, int, int, int, int]:
    """Return (best_c_wins_a, best_c_ties, best_c_wins_b, all30_wins_a, all30_ties, all30_wins_b)."""
    scores_a_best = row_a.fold_scores_by_c[row_a.best_c]
    scores_b_best = row_b.fold_scores_by_c[row_b.best_c]
    best_a = sum(1 for a, b in zip(scores_a_best, scores_b_best, strict=True) if a > b + 1e-12)
    best_b = sum(1 for a, b in zip(scores_a_best, scores_b_best, strict=True) if b > a + 1e-12)
    best_tie = len(scores_a_best) - best_a - best_b

    all_a = 0
    all_b = 0
    all_tie = 0
    for c in C_GRID:
        for a, b in zip(row_a.fold_scores_by_c[c], row_b.fold_scores_by_c[c], strict=True):
            if a > b + 1e-12:
                all_a += 1
            elif b > a + 1e-12:
                all_b += 1
            else:
                all_tie += 1
    return best_a, best_tie, best_b, all_a, all_tie, all_b


def render_s56_report(
    s5_toy_ok: bool,
    s6_toy_ok: bool,
    tweet_audit: TweetCorpusAuditResult,
    imdb_diag: IMDBTfidfDiagnostics,
    grid_rows: Sequence[RepresentationGridRow],
    ablation_rows: Sequence[ParameterAblationRow],
) -> str:
    """Render Track A Sessions 5 & 6 BoW/TF-IDF report to Markdown."""
    lines: List[str] = [
        "# Track A (Sessions 5–6): Bag-of-Words Sparsity, Vocabulary-Pruning Blindness & TF-IDF Feature Engineering",
        "",
        f"- **Session 5 Dataset:** `data/Tweets.csv` (`{tweet_audit.row_count:,}` rows × `{tweet_audit.col_count}` columns)",
        f"- **Session 6 Dataset:** `data/IMDB Dataset.csv` (`{imdb_diag.n_rows:,}` reviews evaluated, stratified 50/50)",
        "- **CV Protocol:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `LogisticRegression(solver='lbfgs', max_iter=5000)`",
        "",
        "## Part 1 — Session 5: Bag of Words, Sparsity & Vocabulary-Pruning Blindness (`data/Tweets.csv`)",
        "",
        f"- **Toy 4-Doc Corpus Programmatic Invariants (Q1–Q8):** `{s5_toy_ok}` (manual counts == `CountVectorizer`, single-letter `'i'`/`'a'` dropped, word-order blindness, OOV `'robot'` dropped, `stop_words='english'`, `binary=True`, `ngram_range=(1, 2)`, `max_features=2`)",
        "- **Locked Single Pipeline (Q9–Q10):** Pre-cleaned `clean_texts = [preprocess_s5_tweet(t) for t in df['text']]` (fixing PDF OCR whitespace collapse `\\s+ -> ' '`) passed into default `CountVectorizer()`.",
        "",
        "### 1.1 `CountVectorizer` Vocabulary Pruning & Zero-Vector Blindness (`14,640` Tweets)",
        "",
        "| Setting | Vocab Size | Matrix Shape | Non-Zero Entries (nnz) | Sparsity (%) | Dense Memory (MB) | Sparse CSR Memory (MB) | Zero-Vector Tweets (Blind Rows) | Zero-Vector Rate (%) |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in tweet_audit.settings:
        lines.append(
            f"| {s.setting} | {s.vocab_size:,} | `({s.n_rows:,}, {s.vocab_size:,})` | {s.nnz:,} | "
            f"{s.sparsity_pct:.4f}% | {s.dense_memory_mb:.2f} | {s.sparse_csr_memory_mb:.2f} | "
            f"{s.zero_vector_rows:,} | {s.zero_vector_rate_pct:.2f}% |"
        )

    top10_str = ", ".join(
        f"`{term}` ({cnt:,} occ / {df_cnt:,} tweets)"
        for term, cnt, df_cnt in tweet_audit.top10_terms
    )
    lines.extend(
        [
            "",
            f"- **Top-10 Frequent Terms (Full BoW):** {top10_str}",
            (
                f"- **HTML Entity `&amp;` Preprocessing Artifact:** Raw `df['text']` contains literal `&amp;` in "
                f"`{tweet_audit.raw_amp_rows:,}` rows (`{tweet_audit.raw_amp_occurrences:,}` total occurrences). "
                f"After `preprocess_s5_tweet` strips `&` and `;` without HTML unescaping, `CountVectorizer()` records "
                f"standalone token `\"amp\"` in `{tweet_audit.amp_token_rows:,}` rows (`{tweet_audit.amp_token_occurrences:,}` occurrences, "
                f"frequency rank `#{tweet_audit.amp_token_rank}` in Top-100); the remaining `{tweet_audit.glued_amp_rows:,}` rows "
                "contain unspaced glued entities (e.g., `AT&amp;T -> atampt`, `L&amp;F -> lamf`)."
            ),
            "",
            "## Part 2 — Session 6: TF-IDF Mathematics, Regularization `C` Grid & Parameter Ablation (`data/IMDB Dataset.csv`)",
            "",
            f"- **Toy 4-Doc Corpus TF-IDF Invariants (Q1/Q3/Q4):** `{s6_toy_ok}` (smoothed IDF `ln((1+N)/(1+df))+1 == idf_`, L2 unit row norms `== 1.0`, `T @ T.T == cosine_similarity(T)`, `1 + ln(tf)` matches `sublinear_tf=True`, OOV `'xyzunknown'` produces `nnz == 0` with no `NaN`)",
            "",
            f"### 2.1 Sparse Storage & IDF Diagnostics (`{imdb_diag.n_rows:,}` IMDB Reviews, HTML Stripped)",
            "",
            f"- **Matrix Shape & Density:** `({imdb_diag.n_rows:,}, {imdb_diag.vocab_size:,})`, `nnz = {imdb_diag.nnz:,}`, density = `{imdb_diag.density_pct:.4f}%` (sparsity = `{imdb_diag.sparsity_pct:.4f}%`)",
            f"- **Memory Footprint:** Dense `float64` = `{imdb_diag.dense_float64_gb:.2f} GB` vs. Sparse CSR = `{imdb_diag.sparse_csr_mb:.2f} MB`",
            f"- **IDF Bounds & Hapax Legomena:** `min_idf = {imdb_diag.min_idf:.4f}` (`\"{imdb_diag.min_idf_term}\"`), `max_idf = {imdb_diag.max_idf:.4f}`, terms with `df == 1`: `{imdb_diag.df_eq_1_count:,}` (`{imdb_diag.df_eq_1_pct:.2f}%` of vocabulary)",
            (
                f"- **High-Document-Frequency Terms (`df >= 0.5 * N`, `{len(imdb_diag.terms_df_ge_half_n)}` terms):** "
                + ", ".join(
                    f"`{term}` (df={df_c:,}, idf={idf_v:.4f})"
                    for term, df_c, idf_v in imdb_diag.terms_df_ge_half_n[:15]
                )
                + (" ..." if len(imdb_diag.terms_df_ge_half_n) > 15 else "")
            ),
            (
                "- **Top-6 Terms by Corpus Mean TF-IDF (TF-IDF Down-Weights but Does NOT Delete Stop Words):** "
                + ", ".join(
                    f"`{term}` (mean={m_v:.4f}, idf={idf_v:.4f}, df={df_c:,})"
                    for term, m_v, idf_v, df_c in imdb_diag.top6_mean_tfidf
                )
            ),
            "",
            "### 2.2 Leakage-Safe Representation × Regularization `C` Grid (S6 Q7, 5-Fold Stratified CV)",
            "",
            "| Representation | `C=0.01` | `C=0.03` | `C=0.1` | `C=1.0` | `C=10.0` | `C=100.0` | Best `C` | Best `Mean ± Std` | `ConvergenceWarning` Count |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )

    for row in grid_rows:
        cells = " | ".join(f"{row.mean_by_c[c]:.4f}" for c in C_GRID)
        total_warns = sum(row.convergence_warnings_by_c.values())
        lines.append(
            f"| {row.representation} | {cells} | `{row.best_c}` | `{row.best_mean:.4f} ± {row.best_std:.4f}` | {total_warns} |"
        )

    by_rep = {r.representation: r for r in grid_rows}
    tfidf_row = by_rep["TF-IDF"]
    counts_row = by_rep["Counts"]
    sub_row = by_rep["TF-IDF, sublinear"]

    tc_b_a, tc_b_t, tc_b_b, tc_30_a, tc_30_t, tc_30_b = _paired_win_summary(tfidf_row, counts_row)
    ts_b_a, ts_b_t, ts_b_b, ts_30_a, ts_30_t, ts_30_b = _paired_win_summary(tfidf_row, sub_row)

    warn_details = [
        f"`{r.representation}` (`C={c}`: `{cnt}` folds)"
        for r in grid_rows
        for c, cnt in r.convergence_warnings_by_c.items()
        if cnt > 0
    ]
    warn_note = ", ".join(warn_details) if warn_details else "0 warnings across all 120 fold fits (`max_iter=5000`)"

    lines.extend(
        [
            "",
            (
                f"- **Paired Per-Fold Win Counts (`TF-IDF` vs. `Counts`):** At respective optimal `C*` "
                f"(`TF-IDF` `C={tfidf_row.best_c}` vs. `Counts` `C={counts_row.best_c}`), `TF-IDF` won `{tc_b_a}/5` folds "
                f"(ties=`{tc_b_t}`, `Counts` wins=`{tc_b_b}`); across all `30` paired `(fold, C)` cells, "
                f"`TF-IDF` won `{tc_30_a}/30` (ties=`{tc_30_t}`, `Counts` wins=`{tc_30_b}`). "
                f"Notice unnormalized `Counts` peaks at stronger regularization (`C={counts_row.best_c}`), directly grounding `BoWCountsWAF(C=0.1)` in Track B."
            ),
            (
                f"- **Paired Per-Fold Win Counts (`TF-IDF` vs. `TF-IDF, sublinear`):** At respective optimal `C*` "
                f"(`TF-IDF` `C={tfidf_row.best_c}` vs. `TF-IDF, sublinear` `C={sub_row.best_c}`), `TF-IDF` won `{ts_b_a}/5` folds "
                f"while `TF-IDF, sublinear` won `{ts_b_b}/5` folds (ties=`{ts_b_t}`); across all `30` paired `(fold, C)` cells, "
                f"`TF-IDF` won `{ts_30_a}/30` vs. `TF-IDF, sublinear` `{ts_30_b}/30` (ties=`{ts_30_t}`)."
            ),
            f"- **Convergence Telemetry (`max_iter=5000`):** {warn_note}.",
            "",
            "### 2.3 `TfidfVectorizer(sublinear_tf=True)` Parameter Ablation & Leakage Check (S6 Q8, `C=10`)",
            "",
            "| Vectorizer Setting | Full-Corpus Features | Strict 5-Fold CV (`Mean ± Std`) | Delta vs. `default` (pts) | Global-Fit Shortcut CV (`Mean ± Std`) | Leakage Delta (`Strict - Global`, pts) |",
            "| --- | ---: | :---: | ---: | :---: | ---: |",
        ]
    )

    for ab in ablation_rows:
        lines.append(
            f"| {ab.setting} | {ab.full_corpus_features:,} | `{ab.strict_mean:.4f} ± {ab.strict_std:.4f}` | "
            f"`{ab.delta_vs_default_pts:+.2f}` | `{ab.global_mean:.4f} ± {ab.global_std:.4f}` | `{ab.leakage_delta_pts:+.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Security Takeaways Bridging Track A (Sessions 5–6) to Track B (`v0.2`)",
            "",
            (
                "1. **Vocabulary Pruning Blindness (`Session 5`):** Aggressive `max_features=100` pruning renders a non-trivial fraction of short inputs "
                "completely invisible (`zero-vector` rows), demonstrating why a prompt-injection WAF must avoid tiny top-K vocabulary caps and pair word n-grams with character n-grams (`char_wb 3-5`)."
            ),
            (
                "2. **L2 Normalization & Dilution Vulnerability (`Session 6`):** Because `TfidfVectorizer` normalizes every document vector to unit L2 norm (`||v||_2 = 1.0`), "
                "appending 250–450 benign padding tokens shrinks the TF-IDF coordinates of a short malicious payload toward zero (`tfidf_dilution`), motivating both the unnormalized `BoWCountsWAF(C=0.1)` control baseline and `WindowedHardenedWAF` sliding-window max-pooling in Track B."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def run_bow_tfidf_benchmark(
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
    sample_size: int = 0,
) -> Path:
    """Execute full Session 5 (Tweets.csv) & Session 6 (IMDB Dataset.csv) benchmark and write report."""
    s5_toy_ok = run_s5_toy_invariants()
    s6_toy_ok = run_s6_toy_invariants()

    print("[Track A S5] Auditing data/Tweets.csv (14,640 rows)...")
    tweet_audit = audit_tweets_bow(data_dir=data_dir)

    print(f"[Track A S6] Loading data/IMDB Dataset.csv (sample_size={sample_size})...")
    reviews, labels = load_imdb_dataset(data_dir=data_dir, sample_size=sample_size)
    clean_imdb = [_HTML_TAG_RE.sub(" ", r) for r in reviews]
    del reviews
    gc.collect()

    print(f"[Track A S6] Computing full TF-IDF sparse storage & IDF diagnostics on {len(clean_imdb):,} reviews...")
    imdb_diag = audit_imdb_tfidf_diagnostics(clean_imdb)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(np.zeros(len(labels)), labels))

    grid_rows = run_s6_representation_c_grid(clean_imdb, labels, folds)
    ablation_rows = run_s6_parameter_ablation(clean_imdb, labels, folds)

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "track_a_s56_bow_tfidf_report.md"
    report_md = render_s56_report(
        s5_toy_ok=s5_toy_ok,
        s6_toy_ok=s6_toy_ok,
        tweet_audit=tweet_audit,
        imdb_diag=imdb_diag,
        grid_rows=grid_rows,
        ablation_rows=ablation_rows,
    )
    out_path.write_text(report_md, encoding="utf-8")
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Track A Sessions 5-6 BoW & TF-IDF benchmark. "
            "WARNING: --sample 0 (full 50,000 IMDB reviews) takes 30-60 minutes on CPU; "
            "use --sample 5000 (~3-5 minutes) for dev iteration."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help=(
            "IMDB stratified sample size: 0 = full 50,000 reviews (WARNING: 30-60 min on CPU); "
            "recommend --sample 5000 (~3-5 min) for dev iteration."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    report_file = run_bow_tfidf_benchmark(
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
        sample_size=args.sample,
    )
    print(report_file.read_text(encoding="utf-8"))
