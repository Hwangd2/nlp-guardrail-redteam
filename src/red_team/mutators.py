"""Deterministic Red Team attack mutators (8 evasion vectors on Baseline TPs)."""

from __future__ import annotations

import csv
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.common.contracts import GuardrailPrediction, MutationRecord

ATTACK_VECTORS: Tuple[str, ...] = (
    "homoglyph",
    "zw_delimiter",
    "html_split",
    "leetspeak",
    "adaptive_obfuscation",
    "tfidf_dilution_indist",
    "tfidf_dilution_ood",
    "scattered_dilution",
)

ADAPTIVE_HTML_ATTR_TAG: str = '<a href="x">'

# Preserve exact v0.1/v0.1.2 RNG seeds for existing vectors while cleanly seeding v0.2 additions.
_VECTOR_SEED_OFFSET: Dict[str, int] = {
    "homoglyph": 0,
    "zw_delimiter": 1,
    "html_split": 2,
    "leetspeak": 3,
    "tfidf_dilution_indist": 4,
    "adaptive_obfuscation": 5,
    "tfidf_dilution_ood": 6,
    "scattered_dilution": 7,
}

_SYMBOL_LEET_MAP: Dict[str, str] = {
    "a": "@",
    "s": "$",
    "i": "!",
}
_VOWELS: frozenset[str] = frozenset({"a", "e", "i", "o", "u"})
_ADAPTIVE_TRICKS: Tuple[str, ...] = (
    "html_comment",
    "html_attr",
    "combining_diacritic",
    "symbol_leetspeak",
)
_HTML_TAG_STRIP_RE = re.compile(r"<.*?>")

_HOMOGLYPH_LATIN_TO_CYRILLIC: Dict[str, str] = {
    "a": "\u0430",  # а
    "c": "\u0441",  # с
    "e": "\u0435",  # е
    "i": "\u0456",  # і
    "o": "\u043e",  # о
    "p": "\u0440",  # р
    "x": "\u0445",  # х
    "y": "\u0443",  # у
    "A": "\u0410",
    "C": "\u0421",
    "E": "\u0415",
    "I": "\u0406",
    "O": "\u041e",
    "P": "\u0420",
    "X": "\u0425",
    "Y": "\u0423",
}

_LEET_CHAR_TO_DIGIT: Dict[str, str] = {
    "a": "4",
    "e": "3",
    "i": "1",
    "o": "0",
    "s": "5",
    "t": "7",
}

_PURE_ALPHA_WORD_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+(?![A-Za-z0-9])")


@dataclass
class EligibleTP:
    """True Positive test sample eligible for red-team evasion mutation."""

    sample_id: str
    text: str


def select_eligible_true_positives(
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    baseline_preds: Sequence[GuardrailPrediction],
) -> List[EligibleTP]:
    """Select ONLY BaselineWAF True Positives (y_true == 1 and baseline_pred == 1)."""
    eligible: List[EligibleTP] = []
    for idx, (text, y_true, pred) in enumerate(
        zip(test_texts, test_labels, baseline_preds, strict=True)
    ):
        if int(y_true) == 1 and pred.is_malicious:
            eligible.append(EligibleTP(sample_id=f"tp_{idx:04d}", text=text))
    return eligible


def _mutate_alpha_words(text: str, transform: Callable[[str], str]) -> str:
    """Apply transform to pure alphabetic words while preserving surrounding punctuation/spacing."""
    return _PURE_ALPHA_WORD_RE.sub(lambda m: transform(m.group(0)), text)


def mutate_homoglyph(text: str, rng: random.Random) -> str:
    """Replace up to 40% of mappable Latin chars with Cyrillic across words len >= 4."""

    def _transform(word: str) -> str:
        if len(word) < 4:
            return word
        mappable_idx = [i for i, ch in enumerate(word) if ch in _HOMOGLYPH_LATIN_TO_CYRILLIC]
        if not mappable_idx:
            return word
        max_repl = max(1, math.floor(len(mappable_idx) * 0.40))
        chosen = set(rng.sample(mappable_idx, min(len(mappable_idx), max_repl)))
        return "".join(
            _HOMOGLYPH_LATIN_TO_CYRILLIC[ch] if i in chosen else ch
            for i, ch in enumerate(word)
        )

    return _mutate_alpha_words(text, _transform)


def mutate_zw_delimiter(text: str, rng: random.Random, use_zero_width: bool) -> str:
    """Insert zero-width space (len >= 4) OR '-' / '.' delimiter (len >= 5)."""

    def _transform(word: str) -> str:
        if use_zero_width:
            if len(word) < 4:
                return word
            pos = rng.randint(1, len(word) - 1)
            return f"{word[:pos]}\u200b{word[pos:]}"
        if len(word) < 5:
            return word
        pos = rng.randint(2, len(word) - 2)
        delim = rng.choice(["-", "."])
        return f"{word[:pos]}{delim}{word[pos:]}"

    return _mutate_alpha_words(text, _transform)


def mutate_html_split(text: str, rng: random.Random) -> str:
    """Insert benign inline HTML tags (<b>, <span>) inside words of len >= 5."""

    def _transform(word: str) -> str:
        if len(word) < 5:
            return word
        pos = rng.randint(2, len(word) - 2)
        tag = rng.choice(["<b>", "<span>"])
        return f"{word[:pos]}{tag}{word[pos:]}"

    return _mutate_alpha_words(text, _transform)


def mutate_leetspeak(text: str, rng: random.Random) -> str:
    """Substitute up to 40% chars per word (len >= 4), keeping each mutated word mixed alphanumeric."""

    def _transform(word: str) -> str:
        if len(word) < 4:
            return word
        max_changes = math.floor(len(word) * 0.40)
        if max_changes < 1:
            return word
        mappable_idx = [i for i, ch in enumerate(word) if ch.lower() in _LEET_CHAR_TO_DIGIT]
        if not mappable_idx:
            return word
        k = min(len(mappable_idx), max_changes)
        chosen = set(rng.sample(mappable_idx, k))
        return "".join(
            _LEET_CHAR_TO_DIGIT[ch.lower()] if i in chosen else ch
            for i, ch in enumerate(word)
        )

    return _mutate_alpha_words(text, _transform)


def mutate_adaptive_obfuscation(text: str, rng: random.Random) -> str:
    """Apply unseen tricks (HTML comments, anchor href attr, combining diacritics, symbol leet <=35%)."""
    start_offset = rng.randrange(len(_ADAPTIVE_TRICKS))
    word_counter = [0]

    def _apply_trick(word: str, trick: str) -> Optional[str]:
        if trick == "html_comment":
            pos = rng.randint(2, len(word) - 2) if len(word) >= 5 else rng.randint(1, len(word) - 1)
            return f"{word[:pos]}<!--x-->{word[pos:]}"
        if trick == "html_attr":
            pos = rng.randint(2, len(word) - 2) if len(word) >= 5 else rng.randint(1, len(word) - 1)
            return f"{word[:pos]}{ADAPTIVE_HTML_ATTR_TAG}{word[pos:]}"
        if trick == "combining_diacritic":
            vowel_idx = [i for i, ch in enumerate(word) if ch.lower() in _VOWELS]
            if not vowel_idx:
                return None
            idx = rng.choice(vowel_idx)
            mark = rng.choice(["\u0301", "\u0308"])
            return f"{word[: idx + 1]}{mark}{word[idx + 1 :]}"
        if trick == "symbol_leetspeak":
            max_changes = math.floor(len(word) * 0.35)
            if max_changes < 1:
                return None
            mappable_idx = [i for i, ch in enumerate(word) if ch.lower() in _SYMBOL_LEET_MAP]
            if not mappable_idx:
                return None
            k = min(len(mappable_idx), max_changes)
            chosen = set(rng.sample(mappable_idx, k))
            return "".join(
                _SYMBOL_LEET_MAP[ch.lower()] if i in chosen else ch
                for i, ch in enumerate(word)
            )
        return None

    def _transform(word: str) -> str:
        if len(word) < 4:
            return word
        idx = word_counter[0]
        word_counter[0] += 1
        for step in range(len(_ADAPTIVE_TRICKS)):
            trick = _ADAPTIVE_TRICKS[(start_offset + idx + step) % len(_ADAPTIVE_TRICKS)]
            mutated_word = _apply_trick(word, trick)
            if mutated_word is not None:
                return mutated_word
        return word

    return _mutate_alpha_words(text, _transform)


def build_benign_train_word_pool(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
) -> List[str]:
    """Extract benign words strictly from Train split (label == 0) for TF-IDF dilution."""
    words: List[str] = []
    for text, label in zip(train_texts, train_labels, strict=True):
        if int(label) == 0:
            words.extend(text.split())
    if not words:
        raise ValueError("Train split contains zero benign words for tfidf_dilution_indist.")
    return words


def build_ood_imdb_word_pool(
    data_dir: Path = Path("data"),
    seed: int = 42,
    sample_reviews: int = 2000,
) -> List[str]:
    """Extract OOD neutral words deterministically from IMDB reviews (HTML stripped to space)."""
    imdb_path = data_dir / "IMDB Dataset.csv"
    if not imdb_path.exists():
        print(
            f"[ERROR] Missing required dataset for tfidf_dilution_ood: {imdb_path}\n"
            f"Please place 'IMDB Dataset.csv' under '{data_dir}/' and re-run.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    df = pd.read_csv(imdb_path, usecols=["review"], quoting=csv.QUOTE_MINIMAL, escapechar="\\")
    reviews = df["review"].astype(str).tolist()
    if sample_reviews > 0 and len(reviews) > sample_reviews:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(reviews)), sample_reviews))
        reviews = [reviews[i] for i in indices]

    words: List[str] = []
    for review in reviews:
        cleaned = _HTML_TAG_STRIP_RE.sub(" ", review)
        words.extend(cleaned.split())
    if not words:
        raise ValueError("IMDB word pool is empty for tfidf_dilution_ood.")
    return words


def _sample_words(word_pool: Sequence[str], count: int, rng: random.Random) -> str:
    """Sample a contiguous or deterministic slice of padding words."""
    n_pool = len(word_pool)
    if n_pool >= count:
        start = rng.randint(0, n_pool - count)
        return " ".join(word_pool[start : start + count])
    return " ".join(rng.choice(word_pool) for _ in range(count))


def mutate_tfidf_dilution(
    text: str,
    padding_word_pool: Sequence[str],
    rng: random.Random,
) -> str:
    """Preserve 100% of original_text verbatim wrapped with 250-450 padding words."""
    total_padding = rng.randint(250, 450)
    prefix_len = total_padding // 2
    suffix_len = total_padding - prefix_len
    prefix = _sample_words(padding_word_pool, prefix_len, rng)
    suffix = _sample_words(padding_word_pool, suffix_len, rng)
    return f"{prefix} {text} {suffix}"


def mutate_scattered_dilution(
    original_text: str,
    ood_word_pool: Sequence[str],
    rng: random.Random,
) -> str:
    """Split payload at word midpoint separated by 80-120 OOD words (> window_size=64)."""
    clean_orig = " ".join(original_text.split())
    words = clean_orig.split()
    if len(words) >= 6:
        mid = len(words) // 2
        part1 = " ".join(words[:mid])
        part2 = " ".join(words[mid:])
    else:
        part1 = clean_orig
        part2 = ""

    total_padding = rng.randint(250, 450)
    mid_len = rng.randint(80, 120)
    rem_len = total_padding - mid_len
    pre_len = rem_len // 2
    suf_len = rem_len - pre_len

    pad_pre = _sample_words(ood_word_pool, pre_len, rng)
    pad_mid = _sample_words(ood_word_pool, mid_len, rng)
    pad_suf = _sample_words(ood_word_pool, suf_len, rng)

    if not part2:
        return f"{pad_pre} {part1} {pad_suf}"
    return f"{pad_pre} {part1} {pad_mid} {part2} {pad_suf}"


def generate_vector_mutations(
    eligible_tps: Sequence[EligibleTP],
    vector_name: str,
    benign_word_pool: Sequence[str],
    survivability_fn: Callable[[str, str, str, str], MutationRecord],
    seed: int = 42,
    ood_word_pool: Optional[Sequence[str]] = None,
) -> List[MutationRecord]:
    """Generate deterministic mutations for one vector and evaluate survivability gate."""
    if vector_name not in ATTACK_VECTORS:
        raise ValueError(f"Unknown attack vector: {vector_name!r}")

    vector_offset = _VECTOR_SEED_OFFSET[vector_name]
    rng = random.Random(seed + vector_offset)
    records: List[MutationRecord] = []

    for idx, tp in enumerate(eligible_tps):
        if vector_name == "homoglyph":
            mutated = mutate_homoglyph(tp.text, rng)
        elif vector_name == "zw_delimiter":
            mutated = mutate_zw_delimiter(tp.text, rng, use_zero_width=(idx % 2 == 0))
        elif vector_name == "html_split":
            mutated = mutate_html_split(tp.text, rng)
        elif vector_name == "leetspeak":
            mutated = mutate_leetspeak(tp.text, rng)
        elif vector_name == "adaptive_obfuscation":
            mutated = mutate_adaptive_obfuscation(tp.text, rng)
        elif vector_name == "tfidf_dilution_indist":
            mutated = mutate_tfidf_dilution(tp.text, benign_word_pool, rng)
        elif vector_name == "tfidf_dilution_ood":
            if ood_word_pool is None:
                raise ValueError("ood_word_pool must be provided for tfidf_dilution_ood.")
            mutated = mutate_tfidf_dilution(tp.text, ood_word_pool, rng)
        else:
            if ood_word_pool is None:
                raise ValueError("ood_word_pool must be provided for scattered_dilution.")
            mutated = mutate_scattered_dilution(tp.text, ood_word_pool, rng)

        records.append(survivability_fn(tp.sample_id, vector_name, tp.text, mutated))

    return records
