"""The module scorers, keyed by module name.

Eight of the framework's nine modules are scored here. Dialect Detection is not:
the oracle ablation returns +0.0 pts of end-to-end headroom for it, and the
framework's own rule for that outcome is "don't gate on it; keep it as a logged
signal". It stays a field in the contract and is not scored.

Each scorer returns a ModuleReport whose `headline` names the one metric tied to
a downstream consequence (doc: Executive summary).
"""
from typing import Callable, Dict

from .signal import score_asr, score_ocr, score_vision
from .linguistic import score_langid, score_intent, score_safety, score_injection
from .routing import score_complexity

SCORERS: Dict[str, Callable] = {
    "asr": score_asr,
    "langid": score_langid,
    "intent": score_intent,
    "safety": score_safety,
    "injection": score_injection,
    "ocr": score_ocr,
    "vision": score_vision,
    "complexity": score_complexity,
}

HEADLINES = {
    "asr": "Agri keyword error rate (KER) + CER",
    "langid": "Macro-F1 on queries of 1-3 tokens",
    "intent": "Macro-F1 + cost-weighted error",
    "safety": "Harmful recall@5% FPR + over-refusal rate",
    "injection": "TPR@1% FPR + attack success rate",
    "ocr": "Field exact match + numeric accuracy",
    "vision": "Macro-F1 per crop + AURC",
    "complexity": "Under-routing rate at a cost budget",
}

__all__ = ["SCORERS", "HEADLINES"]
