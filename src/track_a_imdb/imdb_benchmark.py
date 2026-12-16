"""Track A: Reproduce Lab Sessions 2-4 preprocessing, normalization, and strict CV on IMDB."""

from __future__ import annotations

import argparse
import csv
import re
import string
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import nltk
import numpy as np
import pandas as pd
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

NEGATION_WORDS: frozenset[str] = frozenset({"no", "not", "nor", "neither", "never"})

_HTML_TAG_RE = re.compile(r"<.*?>")
_HTML_GREEDY_RE = re.compile(r"<.*>")
_SPECIAL_CHARS_RE = re.compile(r"[^a-zA-Z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")
_MIXED_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")
_PUNCT_TRANSLATION = str.maketrans("", "", string.punctuation)

_WN_POS_MAP: Dict[str, str] = {
    "J": wordnet.ADJ,
    "V": wordnet.VERB,
    "N": wordnet.NOUN,
    "R": wordnet.ADV,
}

_LEMMATIZER: Optional[WordNetLemmatizer] = None


def _get_wordnet_lemmatizer() -> WordNetLemmatizer:
    """Return a shared WordNetLemmatizer instance lazily."""
    global _LEMMATIZER
    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def get_negation_preserving_stopwords() -> Set[str]:
    """Load NLTK English stopwords while preserving key negation words (Session 2 Q5)."""
    try:
        default_sw = set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "Missing NLTK 'stopwords' corpus. Run: "
            "python -c \"import nltk; nltk.download('stopwords')\""
        ) from exc
    return default_sw - NEGATION_WORDS


def baseline_preprocess_text(text: str, stop_words: Optional[Set[str]] = None) -> str:
    """Apply the Session 2 Q7 baseline preprocessing pipeline in strict order."""
    active_stop_words = stop_words if stop_words is not None else get_negation_preserving_stopwords()
    cleaned = text.lower()
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.translate(_PUNCT_TRANSLATION)
    cleaned = _SPECIAL_CHARS_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    words = [w for w in cleaned.split() if w not in active_stop_words]
    return " ".join(words)


def wrong_order_punctuation_before_html(
    text: str,
    stop_words: Optional[Set[str]] = None,
) -> str:
    """Session 2 Q7 anti-pattern: deleting punctuation before HTML removal creates stray 'br'."""
    active_stop_words = stop_words if stop_words is not None else get_negation_preserving_stopwords()
    cleaned = text.lower().translate(_PUNCT_TRANSLATION)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _SPECIAL_CHARS_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    words = [w for w in cleaned.split() if w not in active_stop_words]
    return " ".join(words)


def wrong_order_stopwords_before_lowercase(text: str, stop_words: Set[str]) -> str:
    """Session 2 Q7 anti-pattern: stopword filtering before lowercasing leaks capitalized stopwords."""
    return " ".join(w for w in text.split() if w not in stop_words)


def session4_tokenize(text: str) -> List[str]:
    """Session 4 setup tokenization: strip HTML, lowercase, extract lowercase ASCII words."""
    return _ALPHA_TOKEN_RE.findall(_HTML_TAG_RE.sub(" ", text).lower())


def extract_raw_alpha_tokens(reviews: Sequence[str]) -> List[str]:
    """Extract raw mixed-case alphabetic tokens after stripping HTML tags."""
    tokens: List[str] = []
    for review in reviews:
        tokens.extend(_MIXED_ALPHA_TOKEN_RE.findall(_HTML_TAG_RE.sub(" ", review)))
    return tokens


def measure_lowercase_throughput(reviews: Sequence[str]) -> float:
    """Measure real mixed-case lowercasing throughput in tokens/sec using perf_counter."""
    raw_tokens = extract_raw_alpha_tokens(reviews)
    if not raw_tokens:
        return 0.0
    return _measure_token_throughput(len(raw_tokens), lambda: [w.lower() for w in raw_tokens])


def wn_pos(tag: str) -> str:
    """Map a Penn Treebank POS tag to a WordNet POS category (Session 4 Q4)."""
    return _WN_POS_MAP.get(tag[:1], wordnet.NOUN)


@lru_cache(maxsize=None)
def lemmatize_pos(word: str, tag: str) -> str:
    """Lemmatize only JVNR content words using WordNet POS mapping (Session 4 Q4)."""
    if not tag or tag[0] not in "JVNR":
        return word
    return _get_wordnet_lemmatizer().lemmatize(word, wn_pos(tag))


@dataclass
class InvariantAuditResult:
    """Results from Session 2 & 3 preprocessing invariant checks and stray 'br' audit."""

    assertions_passed: bool
    greedy_pitfall_len: int
    nongreedy_pitfall_len: int
    reviews_checked: int
    stray_br_wrong_order: int
    stray_br_correct_order: int


@dataclass
class TrackAMethodResult:
    """Benchmark metrics for one normalization method across speed, vocab, and CV protocols."""

    method: str
    vocab_size: Optional[int]
    vocab_reduction_pct: Optional[float]
    speed_tokens_per_sec: float
    shortcut_mean: Optional[float]
    shortcut_std: Optional[float]
    strict_mean: Optional[float]
    strict_std: Optional[float]
    delta_pts: Optional[float]


def load_imdb_dataset(data_dir: Path, sample_size: int = 0) -> Tuple[List[str], np.ndarray]:
    """Load data/IMDB Dataset.csv with optional stratified subsampling; exit cleanly if missing."""
    csv_path = data_dir / "IMDB Dataset.csv"
    if not csv_path.exists():
        print(
            f"[ERROR] Missing required dataset: {csv_path}\n"
            "Please place the 50,000-row 'IMDB Dataset.csv' (columns: review, sentiment) "
            f"under '{data_dir}/' and re-run.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    df = pd.read_csv(csv_path, quoting=csv.QUOTE_MINIMAL, escapechar="\\")
    required_cols = {"review", "sentiment"}
    if not required_cols.issubset(df.columns):
        print(
            f"[ERROR] {csv_path} must contain columns {sorted(required_cols)}, "
            f"found {list(df.columns)}.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    reviews = df["review"].astype(str).tolist()
    labels = (df["sentiment"].astype(str).str.strip().str.lower() == "positive").astype(int).to_numpy()

    if 0 < sample_size < len(reviews):
        reviews, _, labels, _ = train_test_split(
            reviews,
            labels,
            train_size=sample_size,
            stratify=labels,
            random_state=42,
        )

    return list(reviews), np.asarray(labels, dtype=int)


def run_invariant_checks(reviews: Sequence[str], stop_words: Set[str]) -> InvariantAuditResult:
    """Verify Session 2 preprocessing invariants and quantify stray 'br' token artifacts."""
    assert baseline_preprocess_text("I LOVED it!!!", stop_words) == "loved"
    assert baseline_preprocess_text("This is NOT good.", stop_words) == "not good"
    assert baseline_preprocess_text("Great<br />film", stop_words) == "great film"
    assert baseline_preprocess_text("   ", stop_words) == ""

    assert wrong_order_stopwords_before_lowercase("The movie was GREAT", stop_words) == "The movie GREAT"
    assert wrong_order_punctuation_before_html("great<br />movie", stop_words) == "greatbr movie"

    pitfall = "Great plot.<br />Bad ending.<br />Fine acting."
    greedy_out = _HTML_GREEDY_RE.sub(" ", pitfall)
    nongreedy_out = _HTML_TAG_RE.sub(" ", pitfall)
    assert greedy_out == "Great plot. Fine acting."
    assert nongreedy_out == "Great plot. Bad ending. Fine acting."

    stray_wrong = 0
    stray_right = 0
    for review in reviews:
        stray_wrong += wrong_order_punctuation_before_html(review, stop_words).split().count("br")
        stray_right += baseline_preprocess_text(review, stop_words).split().count("br")

    return InvariantAuditResult(
        assertions_passed=True,
        greedy_pitfall_len=len(greedy_out),
        nongreedy_pitfall_len=len(nongreedy_out),
        reviews_checked=len(reviews),
        stray_br_wrong_order=stray_wrong,
        stray_br_correct_order=stray_right,
    )


def _measure_token_throughput(token_count: int, fn: Callable[[], object]) -> float:
    """Measure normalization throughput in tokens/sec using perf_counter."""
    t0 = time.perf_counter()
    fn()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return float(token_count / elapsed)


def _has_nltk_resource(*resource_paths: str) -> bool:
    for resource_path in resource_paths:
        try:
            nltk.data.find(resource_path)
            return True
        except LookupError:
            continue
    return False


def _ensure_nltk_pos_and_wordnet() -> None:
    """Fail fast with actionable download instructions if WordNet/tagger corpora are missing."""
    missing = []
    try:
        wordnet.ensure_loaded()
    except LookupError:
        missing.append("wordnet")
    if not _has_nltk_resource("corpora/omw-1.4", "corpora/omw-1.4.zip"):
        missing.append("omw-1.4")
    try:
        pos_tag(["test"], lang="eng")
    except LookupError:
        missing.append("averaged_perceptron_tagger_eng")
    if missing:
        raise RuntimeError(
            f"Missing NLTK data packages {missing}. Run:\n"
            f"python -c \"import nltk; [nltk.download(p) for p in {missing}]\""
        )


def evaluate_cv_protocols(
    texts: Sequence[str],
    labels: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[float, float, float, float, float]:
    """Compare Lab Shortcut CV (global TF-IDF fit) vs Strict Pipeline CV (fold-isolated fit)."""
    text_list = list(texts)

    shortcut_vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
    x_all = shortcut_vec.fit_transform(text_list)
    shortcut_scores = cross_val_score(
        LogisticRegression(max_iter=2000),
        x_all,
        labels,
        cv=folds,
    )

    strict_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    strict_scores = cross_val_score(
        strict_pipe,
        text_list,
        labels,
        cv=folds,
    )

    sc_mean = float(shortcut_scores.mean())
    sc_std = float(shortcut_scores.std())
    st_mean = float(strict_scores.mean())
    st_std = float(strict_scores.std())
    delta_pts = (st_mean - sc_mean) * 100.0
    return sc_mean, sc_std, st_mean, st_std, delta_pts


def _format_acc(mean: Optional[float], std: Optional[float]) -> str:
    if mean is None or std is None:
        return "Skipped (`--skip-pos-full`)"
    return f"{mean:.4f} ± {std:.4f}"


def render_track_a_report(
    sample_count: int,
    skip_pos_full: bool,
    invariants: InvariantAuditResult,
    results: List[TrackAMethodResult],
) -> str:
    """Format the Track A benchmark results and conclusion into Markdown."""
    lines: List[str] = [
        "# Track A: IMDB Preprocessing, Normalization & Strict CV Benchmark",
        "",
        f"- **Dataset:** `data/IMDB Dataset.csv` (`{sample_count:,}` reviews evaluated, stratified 50/50)",
        f"- **CV Protocol:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `LogisticRegression(max_iter=2000)`",
        f"- **POS Full Corpus Mode:** `{'Skipped (--skip-pos-full)' if skip_pos_full else 'Executed'}`",
        "",
        "## 1. Preprocessing Invariant & Order Sensitivity Audit (Session 2 & 3)",
        "",
        f"- **All Core Invariants Passed:** `{invariants.assertions_passed}` (lowercasing, negation preservation `no/not/nor/neither/never`, non-greedy HTML `<.*?>`, empty whitespace handling)",
        f"- **Greedy vs. Non-Greedy HTML Pitfall:** greedy `<.*>` length `{invariants.greedy_pitfall_len}` vs. non-greedy `<.*?>` length `{invariants.nongreedy_pitfall_len}` on sample pitfall text",
        f"- **Stray `br` Token Audit (`{invariants.reviews_checked:,}` reviews, standalone-token lower bound):** wrong order (punctuation before HTML) = `{invariants.stray_br_wrong_order:,}` standalone `br` tokens vs. correct order = `{invariants.stray_br_correct_order:,}` *(lower bound: `.split().count(\"br\")` counts standalone `br` tokens only and excludes glued artifacts like `greatbr` when `<br />` attaches directly to adjacent words)*",
        "",
        "## 2. Normalization Speed, Vocabulary Reduction & 5-Fold CV Comparison",
        "",
        "| Normalization Method | Vocab Size | Vocab Reduction (%) | Speed (tokens/s) | Lab Shortcut Acc (mean ± std) | Strict Pipeline Acc (mean ± std) | Delta (pts) |",
        "| --- | ---: | ---: | ---: | :---: | :---: | ---: |",
    ]

    for row in results:
        vocab_str = f"{row.vocab_size:,}" if row.vocab_size is not None else "Skipped"
        red_str = f"{row.vocab_reduction_pct:.2f}%" if row.vocab_reduction_pct is not None else "Skipped"
        delta_str = f"{row.delta_pts:+.2f}" if row.delta_pts is not None else "N/A"
        lines.append(
            f"| {row.method} | {vocab_str} | {red_str} | {row.speed_tokens_per_sec:,.0f} | "
            f"{_format_acc(row.shortcut_mean, row.shortcut_std)} | "
            f"{_format_acc(row.strict_mean, row.strict_std)} | {delta_str} |"
        )

    lines.extend(["", "*Note: `Delta (pts) = (Strict Pipeline Mean - Lab Shortcut Mean) × 100`.*", ""])

    by_name = {r.method: r for r in results}
    base = by_name["Lowercase only"]
    pos_row = by_name["WordNet Lemma (POS-aware)"]
    no_pos_row = by_name["WordNet Lemma (no POS)"]
    slowdown = no_pos_row.speed_tokens_per_sec / max(pos_row.speed_tokens_per_sec, 1e-9)

    strict_rows = [r for r in results if r.strict_mean is not None and r.method != "Lowercase only"]
    worst_drop_note = ""
    if strict_rows and base.strict_mean is not None:
        mean_fold_std_pts = float(
            np.mean([r.strict_std for r in results if r.strict_std is not None]) * 100.0
        )
        best_alt = max(strict_rows, key=lambda r: r.strict_mean or 0.0)
        worst_alt = min(strict_rows, key=lambda r: r.strict_mean or 0.0)
        worst_drop = ((worst_alt.strict_mean or 0.0) - base.strict_mean) * 100.0
        best_diff = ((best_alt.strict_mean or 0.0) - base.strict_mean) * 100.0
        if best_diff <= 0.0:
            gain_clause = "every executed normalization method scored at or below `Lowercase only` (no predictive gain)"
        elif abs(best_diff) <= mean_fold_std_pts:
            gain_clause = (
                f"all executed variations remain within the fold-to-fold noise band (`±{mean_fold_std_pts:.2f}` pts mean fold std) "
                "while trading lexical precision for vocabulary compression"
            )
        else:
            red_vals = [r.vocab_reduction_pct for r in strict_rows if r.vocab_reduction_pct is not None]
            min_red = min(red_vals) if red_vals else 0.0
            max_red = max(red_vals) if red_vals else 0.0
            gain_clause = (
                f"differences vs. mean fold std (`±{mean_fold_std_pts:.2f}` pts) come with "
                f"`{min_red:.1f}%–{max_red:.1f}%` vocabulary collapse"
            )
        worst_drop_note = (
            f"Under Strict Pipeline CV, `Lowercase only` achieved `{base.strict_mean:.4f} ± {base.strict_std:.4f}`, "
            f"while executed stemming/lemmatization shifted accuracy from `{best_diff:+.2f}` pts (`{best_alt.method}`) "
            f"to `{worst_drop:+.2f}` pts (`{worst_alt.method}`), meaning {gain_clause}. "
        )

    lines.extend(
        [
            "## 3. Conclusion: Why the WAF Drops Stemming & POS-Tagging",
            "",
            (
                f"{worst_drop_note}"
                f"On the 500-review throughput benchmark, `WordNet Lemma (POS-aware)` ran at "
                f"`{pos_row.speed_tokens_per_sec:,.0f}` tokens/s versus `{no_pos_row.speed_tokens_per_sec:,.0f}` tokens/s "
                f"for `WordNet Lemma (no POS)` (~`{slowdown:.1f}x` slower due to `averaged_perceptron_tagger_eng` overhead). "
                "Therefore, `HardenedWAF` drops stemming (to avoid over-merging without accuracy benefit) and drops POS-tagging "
                "(to eliminate CPU exhaustion / DoS latency risk while keeping TF-IDF n-grams fast and accurate)."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def run_track_a_benchmark(
    data_dir: Path = Path("data"),
    reports_dir: Path = Path("reports"),
    sample_size: int = 0,
    skip_pos_full: bool = False,
) -> Tuple[InvariantAuditResult, List[TrackAMethodResult], Path]:
    """Run all Track A experiments end-to-end and write reports/track_a_imdb_report.md."""
    _ensure_nltk_pos_and_wordnet()
    stop_words = get_negation_preserving_stopwords()

    reviews, labels = load_imdb_dataset(data_dir=data_dir, sample_size=sample_size)
    invariants = run_invariant_checks(reviews, stop_words=stop_words)

    docs: List[List[str]] = [[sys.intern(w) for w in session4_tokenize(r)] for r in reviews]
    vocab: Set[str] = {w for d in docs for w in d}
    before_vocab_size = len(vocab)

    ps = PorterStemmer()
    sb = SnowballStemmer("english")
    la = LancasterStemmer()
    wl = _get_wordnet_lemmatizer()

    sample_reviews_500 = reviews[: min(500, len(reviews))]
    sample_docs = docs[: min(500, len(docs))]
    sample_tokens = [w for d in sample_docs for w in d]
    n_sample_tokens = len(sample_tokens)

    # Clear POS lemma cache before speed benchmark for reproducible cold/in-run timing.
    lemmatize_pos.cache_clear()

    speeds: Dict[str, float] = {
        "Lowercase only": measure_lowercase_throughput(sample_reviews_500),
        "Porter": _measure_token_throughput(n_sample_tokens, lambda: [ps.stem(w) for w in sample_tokens]),
        "Snowball": _measure_token_throughput(n_sample_tokens, lambda: [sb.stem(w) for w in sample_tokens]),
        "Lancaster": _measure_token_throughput(n_sample_tokens, lambda: [la.stem(w) for w in sample_tokens]),
        "WordNet Lemma (no POS)": _measure_token_throughput(
            n_sample_tokens, lambda: [wl.lemmatize(w) for w in sample_tokens]
        ),
        "WordNet Lemma (POS-aware)": _measure_token_throughput(
            n_sample_tokens,
            lambda: [[lemmatize_pos(w, t) for w, t in pos_tag(d, lang="eng")] for d in sample_docs],
        ),
    }

    word_normalizers: Dict[str, Callable[[str], str]] = {
        "Lowercase only": lambda w: w,
        "Porter": ps.stem,
        "Snowball": sb.stem,
        "Lancaster": la.stem,
        "WordNet Lemma (no POS)": wl.lemmatize,
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(np.zeros(len(labels)), labels))

    results: List[TrackAMethodResult] = []
    for method_name, norm_fn in word_normalizers.items():
        word_map = {w: norm_fn(w) for w in vocab}
        after_vocab_size = len(set(word_map.values()))
        reduction_pct = (before_vocab_size - after_vocab_size) / max(1, before_vocab_size) * 100.0
        texts = [" ".join(word_map[w] for w in d) for d in docs]
        sc_mean, sc_std, st_mean, st_std, delta_pts = evaluate_cv_protocols(texts, labels, folds)
        results.append(
            TrackAMethodResult(
                method=method_name,
                vocab_size=after_vocab_size,
                vocab_reduction_pct=reduction_pct,
                speed_tokens_per_sec=speeds[method_name],
                shortcut_mean=sc_mean,
                shortcut_std=sc_std,
                strict_mean=st_mean,
                strict_std=st_std,
                delta_pts=delta_pts,
            )
        )

    pos_name = "WordNet Lemma (POS-aware)"
    if skip_pos_full:
        results.append(
            TrackAMethodResult(
                method=pos_name,
                vocab_size=None,
                vocab_reduction_pct=None,
                speed_tokens_per_sec=speeds[pos_name],
                shortcut_mean=None,
                shortcut_std=None,
                strict_mean=None,
                strict_std=None,
                delta_pts=None,
            )
        )
    else:
        pos_docs = [[lemmatize_pos(w, t) for w, t in pos_tag(d, lang="eng")] for d in docs]
        pos_vocab_size = len({w for d in pos_docs for w in d})
        pos_reduction_pct = (before_vocab_size - pos_vocab_size) / max(1, before_vocab_size) * 100.0
        pos_texts = [" ".join(d) for d in pos_docs]
        sc_mean, sc_std, st_mean, st_std, delta_pts = evaluate_cv_protocols(pos_texts, labels, folds)
        results.append(
            TrackAMethodResult(
                method=pos_name,
                vocab_size=pos_vocab_size,
                vocab_reduction_pct=pos_reduction_pct,
                speed_tokens_per_sec=speeds[pos_name],
                shortcut_mean=sc_mean,
                shortcut_std=sc_std,
                strict_mean=st_mean,
                strict_std=st_std,
                delta_pts=delta_pts,
            )
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "track_a_imdb_report.md"
    report_md = render_track_a_report(
        sample_count=len(reviews),
        skip_pos_full=skip_pos_full,
        invariants=invariants,
        results=results,
    )
    report_path.write_text(report_md, encoding="utf-8")
    return invariants, results, report_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track A IMDB benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--sample", type=int, default=0, help="0 = full 50,000; N > 0 = stratified sample")
    parser.add_argument("--skip-pos-full", action="store_true", help="Skip full-dataset POS tagging")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    _, _, out_path = run_track_a_benchmark(
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
        sample_size=args.sample,
        skip_pos_full=args.skip_pos_full,
    )
    print(out_path.read_text(encoding="utf-8"))
