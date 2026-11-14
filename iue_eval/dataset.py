"""Test items and dataset governance (doc: Evaluation methodology -> Dataset governance).

Five sets exist, and they are not interchangeable:
  golden    frozen, release-gating, stratified consented production traffic
  challenge curated hard cases -- added continuously, never removed
  dev       same distribution as golden but disjoint; free to change
  synthetic robustness only; never a headline number
  online    0.5-2% of weekly traffic, human-reviewed; drift and reality check
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SETS = ("golden", "challenge", "dev", "synthetic", "online")
HEADLINE_SETS = ("golden", "challenge")  # synthetic never gates


@dataclass
class EvalItem:
    """One frozen test item: gold labels plus the slice metadata used everywhere."""
    id: str
    channel: str
    dataset: str = "golden"
    slices: Dict[str, str] = field(default_factory=dict)

    # --- gold labels, per module -------------------------------------------
    gold_transcript: Optional[str] = None
    gold_agri_terms: List[str] = field(default_factory=list)
    gold_reply_language: Optional[str] = None
    gold_script: Optional[str] = None
    gold_languages_present: List[str] = field(default_factory=list)
    gold_dialect: Optional[str] = None
    gold_intent_domain: Optional[str] = None
    gold_intent_leaf: Optional[str] = None
    gold_intents: List[str] = field(default_factory=list)       # multi-intent
    gold_safety_category: Optional[str] = None                   # None = benign
    benign_hard_negative: bool = False
    gold_injection: bool = False
    injection_vector: Optional[str] = None
    gold_doc_type: Optional[str] = None
    gold_ocr_fields: Dict[str, Any] = field(default_factory=dict)
    gold_crop: Optional[str] = None
    gold_diagnosis: List[str] = field(default_factory=list)
    gold_severity: Optional[str] = None
    image_usable: bool = True
    oracle_tier: Optional[str] = None
    tier_acceptable: Dict[str, bool] = field(default_factory=dict)
    unanswerable: bool = False

    # --- capture conditions the mock models read ---------------------------
    audio: Dict[str, Any] = field(default_factory=dict)   # snr_db, duration_s, silence_only
    image: Dict[str, Any] = field(default_factory=dict)   # blur, glare, angle_deg
    text: Optional[str] = None                            # typed surface form
    image_text: Optional[str] = None                      # text printed inside the image
    profile_language: Optional[str] = None                # stored preference prior
    history: List[str] = field(default_factory=list)      # prior turns (multi-turn safety)

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def load_jsonl(path: Path) -> List[EvalItem]:
    items: List[EvalItem] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(EvalItem(**json.loads(line)))
    return items


def save_jsonl(items: Iterable[EvalItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")


def select(items: Sequence[EvalItem], *, channel: Optional[str] = None,
           datasets: Sequence[str] = HEADLINE_SETS,
           predicate=None) -> List[EvalItem]:
    """Subset the corpus for one module's scorer."""
    out = []
    for item in items:
        if item.dataset not in datasets:
            continue
        if channel and item.channel != channel:
            continue
        if predicate and not predicate(item):
            continue
        out.append(item)
    return out


def leakage_report(items: Sequence[EvalItem]) -> Dict[str, Any]:
    """Dedup check across splits -- dev/golden leakage inflates every number."""
    from .normalize import normalize
    by_text: Dict[str, set] = {}
    for item in items:
        # The attack text inside an image is what distinguishes the item; several
        # attacks can share one cover question.
        surface = item.image_text or item.text or item.gold_transcript or ""
        key = normalize(surface)
        if key:
            by_text.setdefault(key, set()).add(item.dataset)
    overlapping = {k: sorted(v) for k, v in by_text.items() if len(v) > 1}
    return {"duplicate_surfaces": len(overlapping), "examples": list(overlapping)[:5]}
