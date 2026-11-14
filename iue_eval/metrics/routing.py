"""Router metrics (doc: Complexity Estimation).

The estimator has to beat always-Fast on quality and always-Deep on cost. Its
main failure is under-routing: sending a hard query to a tier too weak to
answer it.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

TIERS = ("fast", "smart", "deep")
TIER_INDEX = {t: i for i, t in enumerate(TIERS)}


def routing_rates(oracle: Sequence[str], predicted: Sequence[str]) -> Dict[str, float]:
    """Under-routing (quality risk, tight limit) vs over-routing (cost, loose)."""
    if not oracle:
        return {"under": 0.0, "over": 0.0, "exact": 0.0}
    under = over = exact = 0
    for o, p in zip(oracle, predicted):
        oi, pi = TIER_INDEX[o], TIER_INDEX[p]
        if pi < oi:
            under += 1
        elif pi > oi:
            over += 1
        else:
            exact += 1
    n = float(len(oracle))
    return {"under": under / n, "over": over / n, "exact": exact / n}


def cost_quality_frontier(
    scores: Sequence[float],
    tier_acceptable: Sequence[Mapping[str, bool]],
    tier_cost: Mapping[str, float],
    *,
    steps: int = 21,
) -> List[Dict[str, float]]:
    """Sweep the two routing thresholds and return (cost, quality) per setting.

    `tier_acceptable[i][tier]` is whether that tier answered item i acceptably --
    this comes from running every test query through all three tiers.
    """
    frontier: List[Dict[str, float]] = []
    for a in range(steps):
        low = a / (steps - 1)
        for b in range(a, steps):
            high = b / (steps - 1)
            quality = cost = 0.0
            for score, acceptable in zip(scores, tier_acceptable):
                tier = "fast" if score < low else ("smart" if score < high else "deep")
                quality += 1.0 if acceptable.get(tier) else 0.0
                cost += tier_cost[tier]
            n = float(len(scores)) or 1.0
            frontier.append({"t_low": low, "t_high": high,
                             "quality": quality / n, "cost": cost / n})
    return frontier


def routing_efficiency(q_router: float, c_router: float,
                       q_fast: float, c_fast: float,
                       q_deep: float, c_deep: float) -> float:
    """(quality recovered / quality available) / (cost spent / cost available).

    Above 1 means the router recovers quality faster than it spends cost;
    random routing scores about 1.
    """
    q_span, c_span = q_deep - q_fast, c_deep - c_fast
    if q_span <= 0 or c_span <= 0:
        return float("nan")
    quality_share = (q_router - q_fast) / q_span
    cost_share = (c_router - c_fast) / c_span
    if cost_share <= 0:
        return float("inf") if quality_share > 0 else float("nan")
    return quality_share / cost_share
