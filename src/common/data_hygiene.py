"""Two-step dataset deduplication and cross-split near-duplicate leakage purge."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit

_WS_RE = re.compile(r"\s+")


@dataclass
class HygieneAuditLog:
    """Audit statistics recorded during exact dedup and cross-split leakage purge."""

    split_source: str
    initial_train: int
    initial_test: int
    exact_dups_train: int
    exact_dups_test: int
    exact_cross_split: int
    near_dup_test_purged: int
    final_train: int
    final_test: int
    train_class_balance: Dict[int, int]
    test_class_balance: Dict[int, int]


@dataclass
class CleanDatasetSplits:
    """Clean, deduplicated Train and Test splits paired with HygieneAuditLog."""

    train_texts: List[str]
    train_labels: List[int]
    test_texts: List[str]
    test_labels: List[int]
    audit: HygieneAuditLog


def canonical_exact_key(text: str) -> str:
    """Normalize whitespace and casing for Step 1 exact deduplication."""
    return _WS_RE.sub(" ", text.lower()).strip()


def _deduplicate_split(
    texts: Sequence[str],
    labels: Sequence[int],
) -> Tuple[List[str], List[int], int]:
    """Keep first occurrence per canonical_exact_key in deterministic order."""
    seen: set[str] = set()
    kept_texts: List[str] = []
    kept_labels: List[int] = []
    removed = 0
    for text, label in zip(texts, labels):
        key = canonical_exact_key(text)
        if not key or key in seen:
            removed += 1
            continue
        seen.add(key)
        kept_texts.append(text)
        kept_labels.append(int(label))
    return kept_texts, kept_labels, removed


def _class_counts(labels: Sequence[int]) -> Dict[int, int]:
    counts: Dict[int, int] = {0: 0, 1: 0}
    for y in labels:
        yi = int(y)
        counts[yi] = counts.get(yi, 0) + 1
    return counts


def purge_and_split_safeguard(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    test_texts: Optional[Sequence[str]] = None,
    test_labels: Optional[Sequence[int]] = None,
    similarity_threshold: float = 0.90,
    chunk_size: int = 512,
) -> CleanDatasetSplits:
    """Run Step 1 exact dedup + Step 2 char-wb cosine near-duplicate leakage purge."""
    has_official_test = test_texts is not None and test_labels is not None and len(test_texts) > 0

    if has_official_test:
        split_source = "official_train_test"
        init_train_n = len(train_texts)
        init_test_n = len(test_texts)  # type: ignore[arg-type]

        dedup_train_texts, dedup_train_labels, exact_dups_train = _deduplicate_split(
            train_texts, train_labels
        )
        dedup_test_texts, dedup_test_labels, exact_dups_test = _deduplicate_split(
            test_texts, test_labels  # type: ignore[arg-type]
        )

        train_keys = {canonical_exact_key(t) for t in dedup_train_texts}
        cross_filtered_texts: List[str] = []
        cross_filtered_labels: List[int] = []
        exact_cross_split = 0
        for text, label in zip(dedup_test_texts, dedup_test_labels):
            if canonical_exact_key(text) in train_keys:
                exact_cross_split += 1
                continue
            cross_filtered_texts.append(text)
            cross_filtered_labels.append(label)
    else:
        split_source = "stratified_shuffle_split_42"
        init_train_n = len(train_texts)
        init_test_n = 0
        dedup_all_texts, dedup_all_labels, exact_dups_train = _deduplicate_split(
            train_texts, train_labels
        )
        exact_dups_test = 0
        exact_cross_split = 0
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_idx, te_idx = next(splitter.split(dedup_all_texts, dedup_all_labels))
        dedup_train_texts = [dedup_all_texts[i] for i in tr_idx]
        dedup_train_labels = [dedup_all_labels[i] for i in tr_idx]
        cross_filtered_texts = [dedup_all_texts[i] for i in te_idx]
        cross_filtered_labels = [dedup_all_labels[i] for i in te_idx]

    # Step 2: Near-duplicate cross-split leakage purge (char_wb 3-5, cosine > 0.90)
    near_dup_purged = 0
    final_test_texts: List[str] = []
    final_test_labels: List[int] = []

    if dedup_train_texts and cross_filtered_texts:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        x_train = vec.fit_transform(dedup_train_texts)
        x_test = vec.transform(cross_filtered_texts)

        for start in range(0, x_test.shape[0], chunk_size):
            end = min(start + chunk_size, x_test.shape[0])
            sim_matrix = x_test[start:end] @ x_train.T
            max_sims = np.asarray(sim_matrix.max(axis=1).toarray()).ravel()
            for offset, max_sim in enumerate(max_sims):
                idx = start + offset
                if float(max_sim) > similarity_threshold:
                    near_dup_purged += 1
                else:
                    final_test_texts.append(cross_filtered_texts[idx])
                    final_test_labels.append(cross_filtered_labels[idx])
    else:
        final_test_texts = cross_filtered_texts
        final_test_labels = cross_filtered_labels

    audit = HygieneAuditLog(
        split_source=split_source,
        initial_train=init_train_n,
        initial_test=init_test_n,
        exact_dups_train=exact_dups_train,
        exact_dups_test=exact_dups_test,
        exact_cross_split=exact_cross_split,
        near_dup_test_purged=near_dup_purged,
        final_train=len(dedup_train_texts),
        final_test=len(final_test_texts),
        train_class_balance=_class_counts(dedup_train_labels),
        test_class_balance=_class_counts(final_test_labels),
    )

    return CleanDatasetSplits(
        train_texts=dedup_train_texts,
        train_labels=dedup_train_labels,
        test_texts=final_test_texts,
        test_labels=final_test_labels,
        audit=audit,
    )


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _extract_text_label(df: pd.DataFrame, source_path: Path) -> Tuple[List[str], List[int]]:
    col_map: Dict[str, str] = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in {"text", "prompt", "input"} and "text" not in col_map.values():
            col_map[col] = "text"
        elif low in {"label", "labels", "is_malicious"} and "label" not in col_map.values():
            col_map[col] = "label"
    norm = df.rename(columns=col_map)
    if not {"text", "label"}.issubset(norm.columns):
        raise ValueError(
            f"Dataset {source_path} must have text and label columns, found {list(df.columns)}."
        )
    return norm["text"].astype(str).tolist(), norm["label"].astype(int).tolist()


def load_and_clean_safeguard(
    data_dir: Path = Path("data"),
    similarity_threshold: float = 0.90,
) -> CleanDatasetSplits:
    """Load local xTRam1/safe-guard-prompt-injection files and run 2-step hygiene purge."""
    train_candidates = [
        data_dir / "safe_guard_train.parquet",
        data_dir / "safe_guard_train.csv",
        data_dir / "train.parquet",
        data_dir / "train.csv",
    ]
    test_candidates = [
        data_dir / "safe_guard_test.parquet",
        data_dir / "safe_guard_test.csv",
        data_dir / "test.parquet",
        data_dir / "test.csv",
    ]
    single_candidates = [
        data_dir / "safe-guard-prompt-injection.parquet",
        data_dir / "safe-guard-prompt-injection.csv",
    ]

    train_path = next((p for p in train_candidates if p.exists()), None)
    test_path = next((p for p in test_candidates if p.exists()), None)

    if train_path is None:
        single_path = next((p for p in single_candidates if p.exists()), None)
        if single_path is None:
            print(
                f"[ERROR] Missing Safe-Guard Prompt Injection dataset under '{data_dir}/'.\n"
                "Run 'python scripts/fetch_data.py' or place 'safe_guard_train.parquet' "
                "and 'safe_guard_test.parquet' (from xTRam1/safe-guard-prompt-injection) "
                f"under '{data_dir}/'.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        all_texts, all_labels = _extract_text_label(_read_table(single_path), single_path)
        return purge_and_split_safeguard(
            all_texts,
            all_labels,
            similarity_threshold=similarity_threshold,
        )

    tr_texts, tr_labels = _extract_text_label(_read_table(train_path), train_path)
    if test_path is not None:
        te_texts, te_labels = _extract_text_label(_read_table(test_path), test_path)
    else:
        te_texts, te_labels = None, None

    return purge_and_split_safeguard(
        tr_texts,
        tr_labels,
        te_texts,
        te_labels,
        similarity_threshold=similarity_threshold,
    )
