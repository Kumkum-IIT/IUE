"""Oracle ablation (doc: System-level evaluation -> Oracle ablation).

Replace one module's output with its gold label, rerun the downstream pipeline,
and measure end-to-end answer acceptability on the same items. The gain is that
module's headroom: the most end-to-end quality you could recover by perfecting
it. Rank by headroom to set engineering priorities.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .dataset import EvalItem
from .downstream import acceptability, answer_acceptable, attribution
from .pipeline import MODULES, MockIUE
from .stats import bootstrap_ci, mcnemar

# Some substitutions only make sense on part of the corpus.
SUBSET = {
    "asr": lambda i: i.channel == "voice",
    "ocr": lambda i: bool(i.gold_ocr_fields),
    "vision": lambda i: bool(i.gold_crop),
}


def run(items: Sequence[EvalItem], engine: MockIUE, *,
        modules: Sequence[str] = MODULES, resamples: int = 300,
        seed: int = 20261113) -> Dict[str, object]:
    """Baseline, one substitution per module, and the all-gold ceiling."""
    baseline_outputs = {i.id: engine.run(i) for i in items}
    baseline_flags = {i.id: answer_acceptable(i, baseline_outputs[i.id])[0] for i in items}
    baseline = sum(1 for v in baseline_flags.values() if v) / len(items) if items else float("nan")

    rows: List[Dict[str, object]] = [{
        "configuration": "All predicted (baseline)", "module": None,
        "acceptable": baseline, "headroom_pts": None, "n": len(items), "p_value": None,
    }]

    for module in modules:
        predicate = SUBSET.get(module)
        subset = [i for i in items if predicate(i)] if predicate else list(items)
        if not subset:
            continue
        swapped = {i.id: engine.run(i, gold_modules=(module,)) for i in subset}
        swapped_flags = [answer_acceptable(i, swapped[i.id])[0] for i in subset]
        base_flags = [baseline_flags[i.id] for i in subset]
        after = sum(1 for f in swapped_flags if f) / len(subset)
        before = sum(1 for f in base_flags if f) / len(subset)
        point, lo, hi = bootstrap_ci(
            list(zip(base_flags, swapped_flags)),
            lambda pairs: (sum(1 for _, s in pairs if s) - sum(1 for b, _ in pairs if b)) / len(pairs),
            resamples=resamples, seed=seed)
        test = mcnemar(base_flags, swapped_flags)
        rows.append({
            "configuration": "Gold %s" % module, "module": module,
            "acceptable": after,
            # Baseline recomputed on the same subset: a module scored on the
            # document or voice slice cannot be compared to the full-corpus row.
            "baseline_on_subset": before,
            "headroom_pts": (after - before) * 100,
            "ci_pts": [lo * 100, hi * 100],
            "n": len(subset),
            "subset": "full corpus" if predicate is None else "%s subset" % module,
            "p_value": test["p_value"],
        })

    all_gold = {i.id: engine.run(i, gold_modules=MODULES) for i in items}
    ceiling = acceptability(items, all_gold)
    rows.append({
        "configuration": "All gold", "module": None, "acceptable": ceiling,
        "headroom_pts": (ceiling - baseline) * 100, "n": len(items),
        "note": "ceiling of the downstream layers", "p_value": None,
    })

    ranked = sorted([r for r in rows if r.get("module")],
                    key=lambda r: -(r["headroom_pts"] or 0.0))
    return {
        "rows": rows,
        "ranked_by_headroom": [(r["module"], round(r["headroom_pts"], 2)) for r in ranked],
        "total_iue_cost_pts": (ceiling - baseline) * 100,
        "error_attribution": attribution(items, baseline_outputs),
        "reading": ("Rank by headroom to set priorities. If 'All gold' is itself low, "
                    "the bottleneck is downstream (retrieval, prompt, model), not the IUE."),
    }
