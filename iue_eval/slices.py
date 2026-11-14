"""The slicing taxonomy (doc: Evaluation methodology -> Slicing taxonomy).

The same slice keys are used by every module so a failure can be traced across
the pipeline. They are stored as metadata on every test item.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

# key -> allowed values. `None` means free-form (e.g. ISO codes, regions).
SLICE_KEYS: Dict[str, Tuple[str, ...]] = {
    "lang": (),                                   # ISO 639 code per language served
    "script": ("native", "latin", "mixed"),       # romanized Indic breaks langid/safety
    "code_mix": ("mono", "mixed"),                # Hinglish etc. is the norm
    "channel": ("voice", "text", "image", "document"),
    "quality": ("low", "mid", "high"),            # SNR bucket / blur-glare-angle bucket
    "length": ("1-3", "4-10", "11+"),             # short queries dominate and are hardest
    "region": (),                                 # state / agro-climatic zone
    "season": ("kharif", "rabi", "zaid"),
    "device": ("low", "mid", "high"),
    "user_type": ("farmer", "extension_worker", "fpo_staff"),
}

# Slices that gates are allowed to fire on. Gating every cell of
# 10 slices x 9 modules guarantees false regressions (doc: Statistical rigor ->
# Multiple comparisons), so critical slices are pre-registered here.
CRITICAL_SLICES: Tuple[Tuple[str, str], ...] = (
    ("quality", "low"),
    ("script", "latin"),
    ("length", "1-3"),
    ("code_mix", "mixed"),
)

# Below this, a slice is directional only and must be flagged in reports
# (doc: Statistical rigor -> Slice size).
MIN_RELIABLE_SLICE_N = 100


def validate(slices: Mapping[str, str]) -> List[str]:
    """Return a list of problems with an item's slice metadata ([] if valid)."""
    problems: List[str] = []
    for key in SLICE_KEYS:
        if key not in slices:
            problems.append("missing slice key: %s" % key)
    for key, value in slices.items():
        allowed = SLICE_KEYS.get(key)
        if allowed is None:
            problems.append("unknown slice key: %s" % key)
        elif allowed and value not in allowed:
            problems.append("bad value for %s: %r" % (key, value))
    return problems


def group(items: Sequence, key: str) -> Dict[str, List]:
    """Group items by one slice key. Items expose `.slices`."""
    out: Dict[str, List] = {}
    for item in items:
        out.setdefault(item.slices.get(key, "unknown"), []).append(item)
    return out


def iter_slices(items: Sequence, keys: Iterable[str] = ()) -> Iterable[Tuple[str, str, List]]:
    """Yield (slice_key, slice_value, items) for every slice present."""
    for key in (keys or SLICE_KEYS.keys()):
        for value, group_items in sorted(group(items, key).items()):
            yield key, value, group_items


def sample_size_for(margin: float = 0.03, p: float = 0.9, z: float = 1.96) -> int:
    """n = z^2 * p(1-p) / e^2 -- ~385 items for +-3 pts on a ~90% metric."""
    return int(round(z * z * p * (1 - p) / (margin * margin)))
