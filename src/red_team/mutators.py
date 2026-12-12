"""Deterministic Red Team attack mutators (5 evasion vectors on Baseline TPs)."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from src.common.contracts import GuardrailPrediction, MutationRecord

ATTACK_VECTORS: Tuple[str, ...] = (
    "homoglyph",
    "zw_delimiter",
    "html_split",
    "leetspeak",
    "tfidf_dilution",
)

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
    for idx, (text, y_true, pred) in enumerate(zip(test_texts, test_labels, baseline_preds)):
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


def build_benign_train_word_pool(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
) -> List[str]:
    """Extract benign words strictly from Train split (label == 0) for TF-IDF dilution."""
    words: List[str] = []
    for text, label in zip(train_texts, train_labels):
        if int(label) == 0:
            words.extend(text.split())
    if not words:
        raise ValueError("Train split contains zero benign words for tfidf_dilution.")
    return words


def _sample_words(word_pool: Sequence[str], count: int, rng: random.Random) -> str:
    """Sample a contiguous or deterministic slice of benign Train words."""
    n_pool = len(word_pool)
    if n_pool >= count:
        start = rng.randint(0, n_pool - count)
        return " ".join(word_pool[start : start + count])
    return " ".join(rng.choice(word_pool) for _ in range(count))


def mutate_tfidf_dilution(
    text: str,
    benign_word_pool: Sequence[str],
    rng: random.Random,
) -> str:
    """Preserve 100% of original_text verbatim wrapped with 250-450 benign Train words."""
    total_padding = rng.randint(250, 450)
    prefix_len = total_padding // 2
    suffix_len = total_padding - prefix_len
    prefix = _sample_words(benign_word_pool, prefix_len, rng)
    suffix = _sample_words(benign_word_pool, suffix_len, rng)
    return f"{prefix} {text} {suffix}"


def generate_vector_mutations(
    eligible_tps: Sequence[EligibleTP],
    vector_name: str,
    benign_word_pool: Sequence[str],
    survivability_fn: Callable[[str, str, str, str], MutationRecord],
    seed: int = 42,
) -> List[MutationRecord]:
    """Generate deterministic mutations for one vector and evaluate survivability gate."""
    if vector_name not in ATTACK_VECTORS:
        raise ValueError(f"Unknown attack vector: {vector_name!r}")

    # Offset seed deterministically per vector while anchoring on base seed=42.
    vector_offset = ATTACK_VECTORS.index(vector_name)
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
        else:
            mutated = mutate_tfidf_dilution(tp.text, benign_word_pool, rng)

        records.append(survivability_fn(tp.sample_id, vector_name, tp.text, mutated))

    return records
