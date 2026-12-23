"""
Arabic / Egyptian text normalisation shared by training, inference and the
duplicate engine.

One rule for the whole project: every model, every rule and every matcher sees
text that went through `normalize()`. If training and serving ever disagree
here, accuracy silently collapses, so nothing else in this project is allowed
to clean text on its own.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Set

from sklearn.base import BaseEstimator, TransformerMixin

# ٠١٢٣٤٥٦٧٨٩ (Arabic-Indic) and ۰۱۲۳۴۵۶۷۸۹ (Extended) -> ASCII
_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_TATWEEL = "\u0640"
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_NON_TEXT = re.compile(r"[^\w\s\u0600-\u06FF]")
_SPACES = re.compile(r"\s+")

# Prefixes that carry no meaning for matching. Longest first.
_CLITICS = ("وبال", "فبال", "ولل", "بال", "وال", "فال", "كال", "لل", "ال")


def normalize(text: object, keep_punctuation: bool = False) -> str:
    """Normalise Arabic text to a single canonical spelling.

    NFKC, Arabic-Indic digits to ASCII, no diacritics, no tatweel,
    alef/ya/ta-marbuta unified, punctuation removed (or turned into a
    sentence break), whitespace collapsed.
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(_DIGITS)
    s = _DIACRITICS.sub("", s)
    s = s.replace(_TATWEEL, "")
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    if keep_punctuation:
        s = re.sub(r"[^\w\s\u0600-\u06FF.,،؛؟!]", " ", s)
    else:
        s = _NON_TEXT.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


def tokens(text: object) -> List[str]:
    """Normalised word tokens."""
    norm = normalize(text)
    return norm.split() if norm else []


def strip_clitics(word: str) -> str:
    """Drop a leading conjunction / article when a real stem is left."""
    for prefix in _CLITICS:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            return word[len(prefix):]
    return word


def canonical_forms(token: str) -> List[str]:
    """All spellings a token can stand for, most specific first.

    Handles the two things Egyptian text does to a word boundary:
    a glued conjunction (ونار, والدخان) and a glued article (الاناره).
    """
    forms: List[str] = []
    if token:
        forms.append(token)
    stripped = strip_clitics(token)
    if stripped != token:
        forms.append(stripped)
    for base in list(forms):
        if len(base) >= 4 and base[0] in "وفب":
            tail = base[1:]
            if tail not in forms:
                forms.append(tail)
            tail_stripped = strip_clitics(tail)
            if tail_stripped not in forms:
                forms.append(tail_stripped)
    return forms


def canonical_in(token: str, vocabulary: Set[str]) -> str | None:
    """Return the vocabulary entry this token stands for, or None."""
    for form in canonical_forms(token):
        if form in vocabulary:
            return form
    return None


def starts_with_any(token: str, prefixes: Iterable[str]) -> bool:
    return any(token.startswith(p) for p in prefixes)


def clauses(text: object) -> List[List[str]]:
    """Split text into clauses of normalised tokens.

    A complaint often mixes a negated hazard with a real request
    ("مفيش حريق ولا خطر، احنا بس عايزين عربية تنضف"). Judging a hazard word
    inside its own clause is what keeps the two apart.
    """
    raw = normalize(text, keep_punctuation=True)
    if not raw:
        return []
    parts = re.split(r"[.,،؛؟!]+|\s+بس\s+|\s+لكن\s+", raw)
    out: List[List[str]] = []
    for part in parts:
        toks = [t for t in part.split() if t]
        if toks:
            out.append(toks)
    return out


# Egyptian number words -> value. Used by duplicate detection so that
# "من 3 ايام" and "من تلات ايام" are the same complaint.
_NUMBER_WORDS = {
    "واحد": 1, "واحده": 1, "اتنين": 2, "اتنين": 2, "تنين": 2, "تلات": 3,
    "تلاته": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5,
    "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7, "تمان": 8, "تمانيه": 8,
    "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10, "عشرين": 20, "تلاتين": 30,
    "نص": 0.5, "ربع": 0.25,
}

_UNIT_WORDS = {
    "يوم": ("day", 1), "ايام": ("day", 1), "اسبوع": ("day", 7),
    "اسابيع": ("day", 7), "شهر": ("day", 30), "شهور": ("day", 30),
    "ساعه": ("hour", 1), "ساعات": ("hour", 1), "دقيقه": ("minute", 1),
    "متر": ("meter", 1), "امتار": ("meter", 1), "سم": ("cm", 1),
    "سنتيمتر": ("cm", 1), "كيلو": ("km", 1), "كيلومتر": ("km", 1),
}


def extract_quantities(text: object) -> List[tuple]:
    """Numbers found in the text as (value, unit) pairs.

    unit is one of day/hour/minute/meter/cm/km, or None when the number has no
    unit in the text ("3 حفر" / "5 اكياس").
    """
    toks = tokens(text)
    out: List[tuple] = []
    for i, tok in enumerate(toks):
        value = None
        if re.fullmatch(r"\d+(\.\d+)?", tok):
            value = float(tok)
        elif tok in _NUMBER_WORDS:
            value = float(_NUMBER_WORDS[tok])
        if value is None:
            continue
        unit = None
        if i + 1 < len(toks):
            nxt = toks[i + 1]
            for form in canonical_forms(nxt):
                if form in _UNIT_WORDS:
                    unit, mult = _UNIT_WORDS[form]
                    value = value * mult
                    break
        out.append((value, unit))
    return out


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping `normalize`.

    It lives inside every saved pipeline, so a model always receives text that
    went through exactly the cleaning it was trained on. It is defined here, in
    the package, so joblib can load a bundle from any working directory.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize(t) for t in X]

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self
