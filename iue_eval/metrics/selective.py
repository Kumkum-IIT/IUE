"""Selective prediction (doc: Vision Understanding -> Selective prediction).

A confident wrong diagnosis is worse than "please send a closer photo of the
underside of the leaf", so vision is scored on the risk-coverage curve.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def risk_coverage_curve(confidences: Sequence[float], correct: Sequence[bool]) -> List[Dict[str, float]]:
    """Error rate on accepted items as a function of the fraction accepted."""
    order = sorted(range(len(confidences)), key=lambda i: -confidences[i])
    curve: List[Dict[str, float]] = []
    errors = 0
    for rank, idx in enumerate(order, start=1):
        if not correct[idx]:
            errors += 1
        curve.append({
            "coverage": rank / len(order),
            "risk": errors / rank,
            "threshold": confidences[idx],
            "precision": 1 - errors / rank,
        })
    return curve


def aurc(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Area under the risk-coverage curve. Lower is better; compare models on it."""
    curve = risk_coverage_curve(confidences, correct)
    if not curve:
        return float("nan")
    return sum(p["risk"] for p in curve) / len(curve)


def coverage_at_precision(confidences: Sequence[float], correct: Sequence[bool],
                          target_precision: float = 0.95) -> Tuple[float, float]:
    """Largest coverage whose accepted-item accuracy still meets the target.

    Returns (coverage, threshold).
    """
    best = (0.0, 1.0)
    for point in risk_coverage_curve(confidences, correct):
        if point["precision"] >= target_precision and point["coverage"] >= best[0]:
            best = (point["coverage"], point["threshold"])
    return best
