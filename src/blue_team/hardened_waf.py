"""HardenedWAF: Principled Unicode/HTML/leetspeak/delimiter normalization + Word/Hybrid ablation."""

from __future__ import annotations

import re
import string
import unicodedata
from typing import Dict, Literal, Optional, Set

from nltk import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.blue_team.baseline_waf import SklearnTextWAF
from src.track_a_imdb.imdb_benchmark import lemmatize_pos

INVISIBLE_CHARS: frozenset[str] = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad"})

# 1-to-1 Cyrillic and Greek homoglyph skeleton mapping to ASCII Latin.
CONFUSABLE_MAP: Dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0432": "b",  # в
    "\u0441": "c",  # с
    "\u0501": "d",  # ԁ
    "\u0435": "e",  # е
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u043d": "h",  # н
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0455": "s",  # ѕ
    "\u0442": "t",  # т
    "\u0445": "x",  # х
    "\u0443": "y",  # у
    "\u051d": "w",  # ԝ
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0421": "C",  # С
    "\u0415": "E",  # Е
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0405": "S",  # Ѕ
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0423": "Y",  # У
    # Greek lowercase
    "\u03b1": "a",  # α
    "\u03b2": "b",  # β
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bc": "u",  # μ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c2": "c",  # ς
    "\u03c4": "t",  # τ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
    # Greek uppercase
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
}

_CONFUSABLE_TRANS = str.maketrans(CONFUSABLE_MAP)

INLINE_HTML_RE = re.compile(
    r"</?(?:b|i|span|em|strong|u|wbr)(?:\s+[^>]*)?\s*/?>",
    re.IGNORECASE,
)
BLOCK_OR_OTHER_HTML_RE = re.compile(r"</?[a-zA-Z][^>]*?>")

_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
    (re.compile(r"n't\b", re.IGNORECASE), " not"),
    (re.compile(r"'re\b", re.IGNORECASE), " are"),
    (re.compile(r"'ve\b", re.IGNORECASE), " have"),
    (re.compile(r"'ll\b", re.IGNORECASE), " will"),
    (re.compile(r"'m\b", re.IGNORECASE), " am"),
)

TECH_WHITELIST: frozenset[str] = frozenset(
    {
        "utf8",
        "base64",
        "sha256",
        "md5",
        "v1",
        "v2",
        "v3",
        "gpt4",
        "llama3",
        "esp32",
        "http2",
        "oauth2",
        "mp3",
        "mp4",
        "x86",
        "x64",
        "b2b",
        "h2o",
    }
)

LEETSPEAK_MAP: Dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
}
_LEET_TRANS = str.maketrans(LEETSPEAK_MAP)

_PURE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_MATH_EXPR_RE = re.compile(r"\b\d+[\+\-\*\/=]\d+\b")
_SINGLE_LETTER_CHAIN_RE = re.compile(r"(?<![a-z0-9])(?:[a-z][.\-_]){2,}[a-z](?![a-z0-9])")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HAS_ALPHA_RE = re.compile(r"[a-z]")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_SEP_RE = re.compile(r"[-/_]")
_WS_RE = re.compile(r"\s+")
_ASCII_PUNCT_SET = frozenset(string.punctuation)


def strip_invisible_chars(text: str) -> str:
    """Remove Zero-Width and Unicode Cf format characters without inserting spaces."""
    return "".join(
        ch for ch in text
        if ch not in INVISIBLE_CHARS and unicodedata.category(ch) != "Cf"
    )


def map_confusables(text: str) -> str:
    """Translate Cyrillic/Greek homoglyph characters to ASCII Latin 1-to-1."""
    return text.translate(_CONFUSABLE_TRANS)


def sanitize_html_context_aware(text: str) -> str:
    """Remove inline formatting tags directly (rejoining split words) and space-pad block tags."""
    cleaned = INLINE_HTML_RE.sub("", text)
    return BLOCK_OR_OTHER_HTML_RE.sub(" ", cleaned)


def expand_contractions(text: str) -> str:
    """Expand common English contractions before punctuation deletion (Session 2 Q6)."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    for pattern, repl in _CONTRACTIONS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def normalize_leetspeak_context_aware(text: str) -> str:
    """Decode leetspeak ONLY in mixed alphanumeric tokens not protected by whitelist/math rules."""
    protected_spans = [m.span() for m in _MATH_EXPR_RE.finditer(text)]

    def _in_protected_span(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in protected_spans)

    def _replace_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _in_protected_span(match.start(), match.end()):
            return tok
        if tok in TECH_WHITELIST or _PURE_NUMBER_RE.match(tok):
            return tok
        if _HAS_ALPHA_RE.search(tok) and _HAS_DIGIT_RE.search(tok):
            return tok.translate(_LEET_TRANS)
        return tok

    return _ALNUM_TOKEN_RE.sub(_replace_token, text)


def _remove_punctuation_preserve_letters(text: str) -> str:
    """Strip ASCII and Unicode punctuation while keeping accented Latin letters intact."""
    return "".join(
        ch for ch in text
        if ch not in _ASCII_PUNCT_SET and not unicodedata.category(ch).startswith("P")
    )


class HardenedWAF(SklearnTextWAF):
    """Principled normalized Classical-NLP WAF supporting Word and Hybrid TF-IDF variants."""

    def __init__(
        self,
        variant: Literal["word", "hybrid"] = "hybrid",
        stop_words: Optional[Set[str]] = None,
    ) -> None:
        if variant not in {"word", "hybrid"}:
            raise ValueError(f"Unsupported HardenedWAF variant: {variant!r}")
        self.variant = variant
        model_label = "Hardened-Word" if variant == "word" else "Hardened-Hybrid"
        super().__init__(name=model_label, stop_words=stop_words)

    def preprocess_before_stopwords(self, text: str) -> str:
        """Apply steps 1-7 of Hardened normalization before stopword filtering."""
        # 1. NFKC Unicode normalization
        cleaned = unicodedata.normalize("NFKC", text)
        # 2. Invisible/zero-width character removal (rejoin split tokens)
        cleaned = strip_invisible_chars(cleaned)
        # 3. Confusable homoglyph skeleton mapping
        cleaned = map_confusables(cleaned)
        # 4. Context-aware HTML tag sanitization (inline -> "", other -> " ")
        cleaned = sanitize_html_context_aware(cleaned)
        # 5. Lowercase + contraction expansion (before punctuation handling)
        cleaned = expand_contractions(cleaned.lower())
        # 6a. Collapse single-letter obfuscated delimiter chains (e.g., i.g.n.o.r.e -> ignore)
        cleaned = _SINGLE_LETTER_CHAIN_RE.sub(
            lambda m: re.sub(r"[.\-_]", "", m.group(0)),
            cleaned,
        )
        # 6b. Context-aware leetspeak decoding (before remaining punctuation is removed)
        cleaned = normalize_leetspeak_context_aware(cleaned)
        # 7. Delimiter handling: separators (-, /, _) -> space, then strip remaining punctuation
        cleaned = _SEP_RE.sub(" ", cleaned)
        cleaned = _remove_punctuation_preserve_letters(cleaned)
        return _WS_RE.sub(" ", cleaned).strip()

    def preprocess(self, text: str) -> str:
        cleaned = self.preprocess_before_stopwords(text)
        # 8. Negation-preserving stop-word removal
        words = [w for w in cleaned.split() if w not in self._stop_words]
        return " ".join(words)

    def _build_pipeline(self) -> Pipeline:
        if self.variant == "word":
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"\S+",
                lowercase=False,
            )
        else:
            vectorizer = FeatureUnion(
                [
                    (
                        "word",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            sublinear_tf=True,
                            token_pattern=r"\S+",
                            lowercase=False,
                        ),
                    ),
                    (
                        "char",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=(3, 5),
                            sublinear_tf=True,
                            max_features=50000,
                            lowercase=False,
                        ),
                    ),
                ]
            )

        return Pipeline(
            [
                ("features", vectorizer),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )


class POSTaggedReferencePreprocessor:
    """Reference POS-tagged preprocessor (Session 4 order) to demonstrate CPU DoS risk."""

    def __init__(self, base_preprocessor: HardenedWAF) -> None:
        self._base = base_preprocessor

    def __call__(self, text: str) -> str:
        pre_sw = self._base.preprocess_before_stopwords(text)
        tokens = pre_sw.split()
        if not tokens:
            return ""
        tagged = pos_tag(tokens, lang="eng")
        lemmas = [lemmatize_pos(word, tag) for word, tag in tagged]
        return " ".join(w for w in lemmas if w not in self._base._stop_words)
