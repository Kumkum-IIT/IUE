"""The agri lexicon that defines the KER denominator.

KER is (missed + substituted lexicon terms) / lexicon terms in the reference,
over crops, varieties, pests, diseases, chemicals, fertilizers, units and mandi
terms. The lexicon is versioned with the test set.
"""
from __future__ import annotations

from pathlib import Path
from typing import Set

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "lexicon_agri.txt"
LEXICON_VERSION = "1.0"


def load(path: Path = DEFAULT_PATH) -> Set[str]:
    terms: Set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                terms.add(line)
    return terms
