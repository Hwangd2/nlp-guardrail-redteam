"""Two-step dataset deduplication, label-conflict hygiene, and cross-split near-duplicate purge."""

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
    """Audit statistics recorded during exact dedup, conflict removal, and leakage purge."""

    split_source: str
    initial_train: int
    initial_test: int
    empty_train: int
    empty_test: int
    exact_dups_train: int
    exact_dups_test: int
    label_conflicts_train_rows: int
    label_conflicts_test_rows: int
    exact_cross_split: int
    cross_split_label_conflicts: int
    near_dup_test_purged: int
    final_train: int
    final_test: int
    train_class_balance: Dict[int, int]
    test_class_balance: Dict[int, int]
    propagated_conflict_train_rows: int = 0
    propagated_conflict_test_rows: int = 0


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


def _deduplicate_split_detailed(
    texts: Sequence[str],
    labels: Sequence[int],
) -> Tuple[List[str], List[int], int, int, int, set[str]]:
    """Return (kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows, conflicted_keys)."""
    key_to_labels: Dict[str, set[int]] = {}
    normalized_pairs: List[Tuple[str, str, int]] = []
    for text, label in zip(texts, labels, strict=True):
        key = canonical_exact_key(text)
        yi = int(label)
        normalized_pairs.append((key, text, yi))
        if key:
            key_to_labels.setdefault(key, set()).add(yi)

    conflicted_keys: set[str] = {k for k, lbls in key_to_labels.items() if len(lbls) > 1}
    seen: set[str] = set()
    kept_texts: List[str] = []
    kept_labels: List[int] = []
    empty_removed = 0
    exact_dups = 0
    label_conflict_rows = 0

    for key, text, yi in normalized_pairs:
        if not key:
            empty_removed += 1
        elif key in conflicted_keys:
            label_conflict_rows += 1
        elif key in seen:
            exact_dups += 1
        else:
            seen.add(key)
            kept_texts.append(text)
            kept_labels.append(yi)

    return kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows, conflicted_keys


def _deduplicate_split(
    texts: Sequence[str],
    labels: Sequence[int],
) -> Tuple[List[str], List[int], int, int, int]:
    """Return (kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows)."""
    kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows, _ = (
        _deduplicate_split_detailed(texts, labels)
    )
    return kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows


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
    """Run Step 1 exact dedup + conflict drop + Step 2 char-wb cosine near-duplicate leakage purge."""
    if len(train_texts) != len(train_labels):
        raise ValueError(
            f"Length mismatch in train split: len(train_texts)={len(train_texts)} != len(train_labels)={len(train_labels)}."
        )
    if (test_texts is None) != (test_labels is None):
        raise ValueError("test_texts and test_labels must both be provided or both be None.")
    if test_texts is not None and test_labels is not None and len(test_texts) != len(test_labels):
        raise ValueError(
            f"Length mismatch in test split: len(test_texts)={len(test_texts)} != len(test_labels)={len(test_labels)}."
        )

    has_official_test = test_texts is not None and test_labels is not None and len(test_texts) > 0

    if has_official_test:
        assert test_texts is not None and test_labels is not None
        split_source = "official_train_test"
        init_train_n = len(train_texts)
        init_test_n = len(test_texts)

        (
            dedup_train_texts,
            dedup_train_labels,
            empty_train,
            exact_dups_train,
            label_conflicts_train_rows,
            train_conflicted_keys,
        ) = _deduplicate_split_detailed(train_texts, train_labels)
        (
            dedup_test_texts,
            dedup_test_labels,
            empty_test,
            exact_dups_test,
            label_conflicts_test_rows,
            test_conflicted_keys,
        ) = _deduplicate_split_detailed(test_texts, test_labels)

        # One-sided propagation pass: purge surviving clean rows whose key was conflicted in the opposite split.
        propagated_conflict_train_rows = 0
        if test_conflicted_keys:
            prop_train_texts: List[str] = []
            prop_train_labels: List[int] = []
            for text, label in zip(dedup_train_texts, dedup_train_labels, strict=True):
                if canonical_exact_key(text) in test_conflicted_keys:
                    propagated_conflict_train_rows += 1
                else:
                    prop_train_texts.append(text)
                    prop_train_labels.append(label)
            dedup_train_texts = prop_train_texts
            dedup_train_labels = prop_train_labels

        propagated_conflict_test_rows = 0
        if train_conflicted_keys:
            prop_test_texts: List[str] = []
            prop_test_labels: List[int] = []
            for text, label in zip(dedup_test_texts, dedup_test_labels, strict=True):
                if canonical_exact_key(text) in train_conflicted_keys:
                    propagated_conflict_test_rows += 1
                else:
                    prop_test_texts.append(text)
                    prop_test_labels.append(label)
            dedup_test_texts = prop_test_texts
            dedup_test_labels = prop_test_labels

        train_key_to_label: Dict[str, int] = {
            canonical_exact_key(t): y
            for t, y in zip(dedup_train_texts, dedup_train_labels, strict=True)
        }
        cross_filtered_texts: List[str] = []
        cross_filtered_labels: List[int] = []
        exact_cross_split = 0
        conflicted_cross_keys: set[str] = set()

        for text, label in zip(dedup_test_texts, dedup_test_labels, strict=True):
            key = canonical_exact_key(text)
            if key in train_key_to_label:
                if train_key_to_label[key] == label:
                    exact_cross_split += 1
                else:
                    conflicted_cross_keys.add(key)
                continue
            cross_filtered_texts.append(text)
            cross_filtered_labels.append(label)

        if conflicted_cross_keys:
            filtered_train_texts: List[str] = []
            filtered_train_labels: List[int] = []
            for text, label in zip(dedup_train_texts, dedup_train_labels, strict=True):
                if canonical_exact_key(text) not in conflicted_cross_keys:
                    filtered_train_texts.append(text)
                    filtered_train_labels.append(label)
            dedup_train_texts = filtered_train_texts
            dedup_train_labels = filtered_train_labels

        cross_split_label_conflicts = len(conflicted_cross_keys)
    else:
        split_source = "stratified_shuffle_split_42"
        init_train_n = len(train_texts)
        init_test_n = 0
        (
            dedup_all_texts,
            dedup_all_labels,
            empty_train,
            exact_dups_train,
            label_conflicts_train_rows,
        ) = _deduplicate_split(train_texts, train_labels)
        empty_test = 0
        exact_dups_test = 0
        label_conflicts_test_rows = 0
        propagated_conflict_train_rows = 0
        propagated_conflict_test_rows = 0
        exact_cross_split = 0
        cross_split_label_conflicts = 0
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

    # Compute final counts and class balances strictly from final post-purge label lists.
    final_train_count = len(dedup_train_labels)
    final_test_count = len(final_test_labels)
    train_balance = _class_counts(dedup_train_labels)
    test_balance = _class_counts(final_test_labels)

    audit = HygieneAuditLog(
        split_source=split_source,
        initial_train=init_train_n,
        initial_test=init_test_n,
        empty_train=empty_train,
        empty_test=empty_test,
        exact_dups_train=exact_dups_train,
        exact_dups_test=exact_dups_test,
        label_conflicts_train_rows=label_conflicts_train_rows,
        label_conflicts_test_rows=label_conflicts_test_rows,
        exact_cross_split=exact_cross_split,
        cross_split_label_conflicts=cross_split_label_conflicts,
        near_dup_test_purged=near_dup_purged,
        final_train=final_train_count,
        final_test=final_test_count,
        train_class_balance=train_balance,
        test_class_balance=test_balance,
        propagated_conflict_train_rows=propagated_conflict_train_rows,
        propagated_conflict_test_rows=propagated_conflict_test_rows,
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
