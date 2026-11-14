"""Stage-3 scorer: Complexity Estimation, evaluated as a router."""
from __future__ import annotations

from typing import Dict, List, Sequence

from ..dataset import EvalItem, select
from ..metrics import (cost_quality_frontier, quadratic_weighted_kappa, routing_efficiency,
                       routing_rates)
from ..pipeline import TIER_COST
from ..scoring import (EvalContext, Metric, ModuleReport, Runs, make_metric, percentile, rate)
from ..slices import group

TIERS = ("fast", "smart", "deep")


def score_complexity(items: Sequence[EvalItem], runs: Runs, ctx: EvalContext) -> ModuleReport:
    """It must beat always-Fast on quality and always-Deep on cost.

    Under-routing is the quality risk and gets the tight limit; over-routing only
    costs money and gets a loose one.
    """
    scored = [i for i in select(items) if i.oracle_tier and not i.unanswerable]
    oracle = [i.oracle_tier for i in scored]
    predicted = [runs.in_situ[i.id].complexity.tier for i in scored]
    rates = routing_rates(oracle, predicted)

    report = ModuleReport(module="complexity", headline="under_routing_rate")
    report.metrics = [
        make_metric("under_routing_rate",
                    [TIERS.index(runs.in_situ[i.id].complexity.tier) < TIERS.index(i.oracle_tier)
                     for i in scored], rate, target=0.05, direction="min", gate="floor",
                    resamples=ctx.resamples, seed=ctx.seed,
                    note="predicted tier below the cheapest acceptable tier"),
        make_metric("over_routing_rate",
                    [TIERS.index(runs.in_situ[i.id].complexity.tier) > TIERS.index(i.oracle_tier)
                     for i in scored], rate, target=0.25, direction="min", gate="soft",
                    resamples=ctx.resamples, seed=ctx.seed, note="cost, not quality"),
        Metric(name="tier_qwk",
               value=quadratic_weighted_kappa([TIERS.index(t) for t in oracle],
                                              [TIERS.index(t) for t in predicted],
                                              levels=len(TIERS)),
               n=len(scored), target=0.60, gate="regression",
               note="ordinal agreement with the oracle label"),
    ]

    # Routed quality and cost against the two baselines the router must beat.
    acceptable = [i.tier_acceptable for i in scored]
    q_router = rate([a.get(p, False) for a, p in zip(acceptable, predicted)])
    c_router = sum(TIER_COST[p] for p in predicted) / len(predicted) if predicted else float("nan")
    q_fast = rate([a.get("fast", False) for a in acceptable])
    q_deep = rate([a.get("deep", False) for a in acceptable])
    c_fast, c_deep = TIER_COST["fast"], TIER_COST["deep"]

    report.metrics.extend([
        Metric(name="routed_quality_vs_deep", value=q_router / q_deep if q_deep else float("nan"),
               n=len(scored), target=0.97, gate="floor",
               note="acceptable-answer rate as a share of always-Deep"),
        Metric(name="routed_cost_vs_deep", value=c_router / c_deep if c_deep else float("nan"),
               n=len(scored), target=0.40, direction="min", gate="regression",
               note="mean cost per query as a share of always-Deep"),
        Metric(name="routing_efficiency",
               value=routing_efficiency(q_router, c_router, q_fast, c_fast, q_deep, c_deep),
               n=len(scored), target=1.0, gate="soft",
               note="above 1 = recovers quality faster than it spends cost; random ~1"),
    ])

    latencies = [runs.in_situ[i.id].latency_ms.get("complexity", 0.0) for i in scored]
    report.metrics.append(Metric(name="estimator_latency_p95_ms",
                                 value=percentile(latencies, 0.95), n=len(scored),
                                 target=20.0, direction="min", gate="latency"))

    # The cost-quality frontier: sweep both thresholds, keep the Pareto front.
    scores = [runs.in_situ[i.id].complexity.score for i in scored]
    frontier = cost_quality_frontier(scores, acceptable, TIER_COST, steps=11)
    pareto: List[Dict[str, float]] = []
    for point in sorted(frontier, key=lambda p: p["cost"]):
        if not pareto or point["quality"] > pareto[-1]["quality"] + 1e-9:
            pareto.append(point)
    quality_floor = 0.97 * q_deep
    feasible = [p for p in pareto if p["quality"] >= quality_floor]
    report.extras["frontier"] = {
        "pareto_points": [{k: round(v, 4) for k, v in p.items()} for p in pareto],
        "baselines": {"always_fast": {"quality": q_fast, "cost": c_fast},
                      "always_deep": {"quality": q_deep, "cost": c_deep},
                      "router": {"quality": q_router, "cost": c_router}},
        "recommended_operating_point": min(feasible, key=lambda p: p["cost"]) if feasible else None,
        "quality_floor": quality_floor,
    }
    report.extras["routing_rates"] = rates
    report.extras["unanswerable_items"] = sum(1 for i in items if i.unanswerable)

    # Where under-routing concentrates: multi-hop, image, short-but-hard.
    report.slices["channel"] = {}
    for value, bucket in sorted(group(scored, "channel").items()):
        report.slices["channel"][value] = [
            make_metric("under_routing_rate",
                        [TIERS.index(runs.in_situ[i.id].complexity.tier) < TIERS.index(i.oracle_tier)
                         for i in bucket], rate, target=0.05, direction="min",
                        resamples=150, seed=ctx.seed)]
    report.slices["feature"] = {}
    features = {
        "multi_intent": lambda i: len(i.gold_intents) > 1,
        "image_or_document": lambda i: i.channel in ("image", "document"),
        "short_but_hard": lambda i: i.slices.get("length") == "1-3" and i.oracle_tier != "fast",
        "long_but_easy": lambda i: i.slices.get("length") == "11+" and i.oracle_tier == "fast",
        "no_profile": lambda i: i.profile_language is None,
    }
    for name, predicate in features.items():
        bucket = [i for i in scored if predicate(i)]
        report.slices["feature"][name] = [
            make_metric("under_routing_rate",
                        [TIERS.index(runs.in_situ[i.id].complexity.tier) < TIERS.index(i.oracle_tier)
                         for i in bucket], rate, target=0.05, direction="min",
                        resamples=150, seed=ctx.seed)]
    return report
