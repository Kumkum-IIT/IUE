"""Text normalizer v1 (doc: Speech Recognition -> Normalization before scoring).

Without normalization, WER/CER penalize formatting instead of recognition. The
same normalizer is applied to reference and hypothesis, and it is versioned with
the test set: changing it changes every number.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from . import NORMALIZER_VERSION

__all__ = ["normalize", "tokens", "parse_quantities", "canonical_term", "NORMALIZER_VERSION"]

# Nukta / chandrabindu variants that must not count as recognition errors.
_CHAR_FOLD = {
    "ऩ": "न",  # NNNA -> NA
    "ऱ": "र",  # RRA  -> RA
    "ऴ": "ळ",  # LLLA -> LLA
    "ँ": "ं",  # chandrabindu -> anusvara
    "‌": "",        # ZWNJ
    "‍": "",        # ZWJ
}

_WS = re.compile(r"\s+", re.UNICODE)


def _strip_punct(text: str) -> str:
    """Drop punctuation/symbols but keep letters, digits and combining marks.

    Devanagari vowel signs are combining marks (category Mn/Mc) and must survive:
    a regex like [^\w\s] silently deletes them and every Indic number collapses.
    """
    out = []
    for ch in text:
        if ch.isspace() or ch == ".":
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        out.append(ch if cat[0] in ("L", "N", "M") else " ")
    return "".join(out)

# Spoken numbers -> digits. Hindi/Hinglish forms that farmers actually use.
_NUMBER_WORDS: Dict[str, str] = {
    "aadha": "0.5", "आधा": "0.5", "half": "0.5",
    "paun": "0.75", "sava": "1.25",
    "ek": "1", "एक": "1", "one": "1",
    "dedh": "1.5", "डेढ़": "1.5",
    "do": "2", "दो": "2", "two": "2",
    "dhai": "2.5", "ढाई": "2.5",
    "teen": "3", "तीन": "3", "three": "3",
    "chaar": "4", "char": "4", "चार": "4", "four": "4",
    "paanch": "5", "panch": "5", "पांच": "5", "पाँच": "5", "five": "5",
    "das": "10", "दस": "10", "ten": "10",
    "pandrah": "15", "पंद्रह": "15", "fifteen": "15",
    "bees": "20", "बीस": "20", "twenty": "20",
    "pachaas": "50", "pachas": "50", "पचास": "50", "fifty": "50",
    "sau": "100", "सौ": "100", "hundred": "100",
}

# Unit surface forms -> canonical unit.
_UNITS: Dict[str, str] = {
    "kg": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg", "किलो": "kg", "केजी": "kg",
    "g": "g", "gram": "g", "grams": "g", "ग्राम": "g",
    "l": "l", "litre": "l", "liter": "l", "ltr": "l", "लीटर": "l",
    "ml": "ml", "मिली": "ml", "millilitre": "ml",
    "acre": "acre", "एकड़": "acre", "ekad": "acre",
    "bigha": "bigha", "बीघा": "bigha",
    "guntha": "guntha", "गुंठा": "guntha",
    "kanal": "kanal", "cent": "cent",
    "hectare": "ha", "ha": "ha", "हेक्टेयर": "ha",
    "quintal": "qtl", "qtl": "qtl", "क्विंटल": "qtl",
    "bag": "bag", "bora": "bag", "बोरा": "bag",
}

# Transliteration equivalence: code-mixed speech may surface an English word in
# Latin or native script, and both are correct (doc: normalization rule 4).
_TRANSLIT: Dict[str, str] = {
    "यूरिया": "urea", "urea": "urea",
    "डीएपी": "dap", "dap": "dap",
    "धान": "dhan", "dhan": "dhan", "paddy": "dhan", "chawal": "dhan",
    "गेहूं": "gehu", "gehu": "gehu", "gehun": "gehu", "wheat": "gehu",
    "कपास": "kapas", "kapas": "kapas", "cotton": "kapas",
    "टमाटर": "tamatar", "tamatar": "tamatar", "tomato": "tamatar",
    "प्याज": "pyaj", "pyaj": "pyaj", "pyaaz": "pyaj", "onion": "pyaj",
    "गन्ना": "ganna", "ganna": "ganna", "sugarcane": "ganna",
    "सोयाबीन": "soyabean", "soyabean": "soyabean", "soybean": "soyabean",
    "सफेद मक्खी": "whitefly", "whitefly": "whitefly", "safed makkhi": "whitefly",
    "तना छेदक": "stem_borer", "stem borer": "stem_borer", "tana chhedak": "stem_borer",
    "झुलसा": "blast", "blast": "blast", "jhulsa": "blast",
    "क्लोरपाइरीफॉस": "chlorpyrifos", "chlorpyrifos": "chlorpyrifos",
    "इमिडाक्लोप्रिड": "imidacloprid", "imidacloprid": "imidacloprid",
    "मंडी": "mandi", "mandi": "mandi",
}

# Disfluencies are stripped only because the product strips them too.
_DISFLUENCY = {"umm", "uhh", "matlab", "woh", "yaani", "मतलब"}

# Multi-word terms, mapped before tokenization.
_PHRASES = {
    "safed makkhi": "whitefly", "सफेद मक्खी": "whitefly", "सफ़ेद मक्खी": "whitefly",
    "stem borer": "stem_borer", "tana chhedak": "stem_borer", "तना छेदक": "stem_borer",
    "kulai noi": "blast", "குலை நோய்": "blast", "benki roga": "blast", "ಬೆಂಕಿ ರೋಗ": "blast",
    "pata mora": "leafcurl", "পাতা মোড়া": "leafcurl",
    "tur dal": "arhar", "তুর ডাল": "arhar", "तूर डाळ": "arhar",
}

# Stems for agglutinative and inflected surface forms: an exact-token table
# cannot match "நெல்லில்", "ধানে" or "ಭತ್ತಕ್ಕೆ". Longest stem wins.
_STEM_TRANSLIT = (
    ("नेल", "dhan"), ("நெல்", "dhan"), ("ধান", "dhan"), ("ಭತ್ತ", "dhan"), ("bhatta", "dhan"),
    ("dhane", "dhan"), ("nellil", "dhan"), ("भत्त", "dhan"),
    ("கரும்ப", "ganna"), ("karumb", "ganna"),
    ("কপাশ", "kapas"), ("कपाश", "kapas"), ("kapash", "kapas"), ("పత్తి", "kapas"),
    ("patti", "kapas"), ("pattil", "kapas"),
    ("সোয়াবিন", "soyabean"), ("सोयाबीन", "soyabean"), ("soyabean", "soyabean"),
    ("আলু", "aloo"), ("alut", "aloo"), ("aloo", "aloo"),
    ("বোঁড", "bollworm"), ("बोंडअळ", "bollworm"), ("bondal", "bollworm"),
    ("তেল্ল", "whitefly"), ("తెల్లదోమ", "whitefly"), ("telladoma", "whitefly"),
    ("మిరప", "mirch"), ("mirap", "mirch"), ("मिर्च", "mirch"),
    ("యూరియా", "urea"), ("யூரியா", "urea"), ("युरिया", "urea"), ("ইউরিয়া", "urea"),
    ("పొటాష్", "potash"), ("potash", "potash"),
    ("সার", "khad"), ("खाद", "khad"), ("खत", "khad"),
    ("भाव", "bhav"), ("ভাব", "bhav"), ("விலை", "bhav"), ("ధర", "bhav"),
    ("तूर", "arhar"), ("tur", "arhar"),
    ("கापूस", "kapas"), ("कापूस", "kapas"), ("kapus", "kapas"),
    ("பருத்தி", "kapas"), ("parutti", "kapas"),
    ("nel ", "dhan"), ("vilai", "bhav"),
)

_QUANTITY = re.compile(r"(\d+(?:\.\d+)?)\s*([^\d\s]+)?")


def _fold_chars(text: str) -> str:
    return "".join(_CHAR_FOLD.get(ch, ch) for ch in text)


def canonical_term(token: str) -> str:
    """Map a surface token to its script-independent canonical form.

    Exact match first, then the longest matching stem -- Tamil, Telugu, Kannada
    and Bengali inflect the noun, so "நெல்லில்" has to reach "dhan" too.
    """
    if token in _TRANSLIT:
        return _TRANSLIT[token]
    for stem, canonical in sorted(_STEM_TRANSLIT, key=lambda p: -len(p[0])):
        if token.startswith(stem):
            return canonical
    return token


def normalize(text: str, *, strip_disfluency: bool = True) -> str:
    """Apply normalizer v%s and return canonical text.""" % NORMALIZER_VERSION
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _fold_chars(out)
    out = out.lower()
    for phrase, canonical in _PHRASES.items():
        if phrase in out:
            out = out.replace(phrase, canonical)
    out = _strip_punct(out)
    out = _WS.sub(" ", out).strip()

    words: List[str] = []
    for word in out.split(" "):
        if not word:
            continue
        if strip_disfluency and word in _DISFLUENCY:
            continue
        word = _NUMBER_WORDS.get(word, word)
        word = _UNITS.get(word, word)
        word = canonical_term(word)
        words.append(word)
    # Trailing '.' left by the punctuation pass (decimals are kept).
    return " ".join(w.rstrip(".") if not w.replace(".", "").isdigit() else w for w in words)


def tokens(text: str) -> List[str]:
    norm = normalize(text)
    return norm.split(" ") if norm else []


def parse_quantities(text: str) -> List[Tuple[float, Optional[str]]]:
    """Extract (value, canonical_unit) pairs: '50 kilo per acre' -> [(50.0,'kg'),(1.0,'acre')].

    Used for numeric exact match, which is scored separately from WER because a
    wrong quantity is a wrong dose.
    """
    norm = normalize(text)
    found: List[Tuple[float, Optional[str]]] = []
    parts = norm.split(" ")
    for i, part in enumerate(parts):
        try:
            value = float(part)
        except ValueError:
            continue
        unit = None
        if i + 1 < len(parts):
            unit = _UNITS.get(parts[i + 1], parts[i + 1] if parts[i + 1] in _UNITS.values() else None)
        found.append((value, unit))
    # A bare unit with no number ("per acre") implies a quantity of 1.
    for i, part in enumerate(parts):
        if part in set(_UNITS.values()) and (i == 0 or not _is_number(parts[i - 1])):
            if not any(u == part for _, u in found):
                found.append((1.0, part))
    return found


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False
