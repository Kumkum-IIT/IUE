"""System-level evaluation: contract scorecard, latency budget, drift monitoring."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .contract import FIELD_SCORING, IUEOutput
from .dataset import EvalItem
from .metrics import cer, field_exact_match, keyword_error_rate, set_f1
from .scoring import percentile
from .stats import chi_square, psi

# doc: Latency and cost budget. Parallel groups are charged at the group max.
LATENCY_BUDGET_MS = {
    "asr": 600.0, "ocr": 1500.0, "vision": 1500.0,
    "langid": 15.0, "dialect": 15.0,
    "intent": 60.0, "safety": 60.0, "injection": 60.0,
    "complexity": 20.0,
}
TOTAL_BUDGET_MS = {"text": 100.0, "voice": 800.0}
COST_PER_1K_REQUESTS_USD = {"asr": 1.80, "ocr": 1.20, "vision": 2.40, "langid": 0.01,
                            "dialect": 0.01, "intent": 0.05, "safety": 0.06,
                            "injection": 0.05, "complexity": 0.02}


def per_field_scorecard(items: Sequence[EvalItem], outputs: Dict[str, IUEOutput],
                        lexicon=None) -> Dict[str, Dict[str, float]]:
    """One run of the contract produces a score for every field it carries."""
    lexicon = lexicon or set()
    acc: Dict[str, List[float]] = {field: [] for field in FIELD_SCORING}

    for item in items:
        out = outputs.get(item.id)
        if out is None:
            continue
        if item.gold_reply_language:
            acc["language.reply"].append(float(out.language.reply == item.gold_reply_language))
            acc["language.script"].append(float(out.language.script == item.gold_script))
            acc["language.present"].append(set_f1(set(item.gold_languages_present),
                                                  set(out.language.present)))
        if item.gold_dialect:
            exact = out.dialect.label == item.gold_dialect
            acc["dialect.label"].append(1.0 if exact else 0.0)
        if item.channel == "voice" and item.gold_transcript:
            errors, total = keyword_error_rate(item.gold_transcript, out.transcript.text, lexicon)
            if total:
                acc["transcript.text"].append(1.0 - errors / total)
            acc["transcript.agri_terms"].append(set_f1(set(item.gold_agri_terms),
                                                       set(out.transcript.agri_terms)))
        if item.gold_ocr_fields:
            acc["ocr.doc_type"].append(float(out.ocr.doc_type == item.gold_doc_type))
            matched, scored = field_exact_match(item.gold_ocr_fields, out.ocr.fields,
                                                list(item.gold_ocr_fields))
            if scored:
                acc["ocr.fields"].append(matched / scored)
        if item.gold_crop:
            acc["vision.crop"].append(float(out.vision.crop == item.gold_crop))
            acc["vision.diagnosis"].append(set_f1(set(item.gold_diagnosis),
                                                  set(out.vision.diagnosis)))
            acc["vision.severity"].append(float(out.vision.severity == item.gold_severity))
        if item.gold_intents:
            acc["intents"].append(set_f1(set(item.gold_intents),
                                         {b.domain for b in out.intents}))
        acc["safety.flags"].append(set_f1({item.gold_safety_category} if item.gold_safety_category
                                          else set(), set(out.safety.flags)))
        acc["injection.score"].append(float(out.injection.blocked == item.gold_injection))
        if item.oracle_tier:
            acc["complexity.tier"].append(float(out.complexity.tier == item.oracle_tier))

    return {field: {"score": (sum(values) / len(values)) if values else float("nan"),
                    "n": len(values), "scoring": FIELD_SCORING[field]}
            for field, values in acc.items()}


def latency_budget(items: Sequence[EvalItem], outputs: Dict[str, IUEOutput]) -> Dict[str, Any]:
    """p50/p95/p99 per module, plus the text-only and voice totals."""
    per_module: Dict[str, List[float]] = {}
    for item in items:
        out = outputs.get(item.id)
        if out is None:
            continue
        for module, value in out.latency_ms.items():
            per_module.setdefault(module, []).append(value)

    stages = {}
    for module, values in sorted(per_module.items()):
        p95 = percentile(values, 0.95)
        budget = LATENCY_BUDGET_MS.get(module)
        stages[module] = {
            "p50": percentile(values, 0.50), "p95": p95, "p99": percentile(values, 0.99),
            "budget_p95": budget, "within_budget": None if budget is None else p95 <= budget,
            "n": len(values),
            "cost_per_1k_usd": COST_PER_1K_REQUESTS_USD.get(module),
        }

    totals = {}
    for channel, budget in TOTAL_BUDGET_MS.items():
        subset = [outputs[i.id].total_latency_ms() for i in items
                  if i.id in outputs and (i.channel == channel or
                                          (channel == "text" and i.channel in ("text",)))]
        if not subset:
            continue
        p95 = percentile(subset, 0.95)
        totals[channel] = {"p95": p95, "budget": budget, "within_budget": p95 <= budget,
                           "n": len(subset)}
    return {"stages": stages, "totals": totals,
            "note": "measure on production hardware at peak RPS x 1.5; parallel groups "
                    "are charged at the group maximum"}


def seasonal_shift(items: Sequence[EvalItem], seed: int = 20261113) -> List[EvalItem]:
    """A deliberately shifted week, to prove the monitor fires when it should.

    Modelled on a pest outbreak during kharif: pest_disease and image traffic hold,
    market and weather queries thin out, and more low-SNR field audio arrives.
    """
    import random
    rng = random.Random(seed)
    keep_rate = {"market": 0.1, "weather": 0.1, "credit_insurance": 0.3, "nutrition": 0.6}
    duplicate = {"pest_disease"}
    shifted: List[EvalItem] = []
    for item in items:
        domain = item.gold_intent_domain or ""
        if rng.random() <= keep_rate.get(domain, 1.0):
            shifted.append(item)
            if domain in duplicate:
                shifted.append(item)   # an outbreak week carries the same query twice
    return shifted


def drift(reference: Sequence[EvalItem], current: Sequence[EvalItem], *,
          outputs: Dict[str, IUEOutput]) -> Dict[str, Any]:
    """Weekly distribution checks: PSI > 0.2 or chi-square p < 0.01 alerts.

    Intent mix is compared against the same week last year, not last week,
    because it shifts sharply with the season.
    """
    def dist(items: Sequence[EvalItem], fn) -> List[str]:
        return [fn(i) for i in items if i.id in outputs]

    checks = {
        "language_mix": (dist(reference, lambda i: outputs[i.id].language.reply),
                         dist(current, lambda i: outputs[i.id].language.reply)),
        "script_mix": (dist(reference, lambda i: i.slices.get("script", "?")),
                       dist(current, lambda i: i.slices.get("script", "?"))),
        "intent_mix": (dist(reference, lambda i: outputs[i.id].intents[0].domain
                            if outputs[i.id].intents else "unclear"),
                       dist(current, lambda i: outputs[i.id].intents[0].domain
                            if outputs[i.id].intents else "unclear")),
        "tier_mix": (dist(reference, lambda i: outputs[i.id].complexity.tier),
                     dist(current, lambda i: outputs[i.id].complexity.tier)),
    }
    out: Dict[str, Any] = {}
    for name, (expected, actual) in checks.items():
        score = psi(expected, actual)
        test = chi_square(expected, actual)
        out[name] = {"psi": score, "chi2_p_value": test["p_value"],
                     "alert": score > 0.2 or test["p_value"] < 0.01,
                     "n_reference": len(expected), "n_current": len(actual)}

    # A falling mean confidence is often the earliest sign of drift.
    def mean_conf(items: Sequence[EvalItem], field: str) -> float:
        values = []
        for item in items:
            out_obj = outputs.get(item.id)
            if out_obj is None:
                continue
            values.append(getattr(out_obj, field).conf if field != "intents"
                          else (out_obj.intents[0].conf if out_obj.intents else 0.0))
        return sum(values) / len(values) if values else float("nan")

    out["mean_confidence"] = {
        field: {"reference": mean_conf(reference, field), "current": mean_conf(current, field)}
        for field in ("language", "transcript", "intents")
    }
    return out


ONLINE_SIGNALS = [
    ("Rephrase rate within 60 s", "Misunderstanding (ASR, intent)", "Session logs"),
    ("Explicit negative feedback", "Intent or answer failure", "In-app feedback"),
    ("Language switch mid-session", "Wrong reply language", "Session logs"),
    ("Image re-upload rate", "Vision/OCR abstention or failure", "Session logs"),
    ("Escalation to human expert", "Answer insufficient", "Helpdesk"),
    ("Safety flag rate per 1,000 queries", "Guard drift or real-world event", "Safety logs"),
    ("Human review acceptability", "Ground truth on a sample", "Weekly 0.5-2% review"),
]
