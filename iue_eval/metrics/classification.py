"""Classifier metrics (doc: Intent Classification -> Metrics; cost-weighted errors).

Macro-F1 with a per-class recall floor is used because micro-F1 hides failures
on rare, high-stakes intents such as poisoning or crop-loss claims.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

Labels = Sequence[str]


def confusion_matrix(y_true: Labels, y_pred: Labels) -> Dict[str, Dict[str, int]]:
    classes = sorted(set(y_true) | set(y_pred))
    matrix = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def per_class_prf(y_true: Labels, y_pred: Labels) -> Dict[str, Dict[str, float]]:
    classes = sorted(set(y_true) | set(y_pred))
    out: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": float(tp + fn)}
    return out


def macro_f1(y_true: Labels, y_pred: Labels) -> float:
    scores = per_class_prf(y_true, y_pred)
    present = [s for cls, s in scores.items() if s["support"] > 0]
    return sum(s["f1"] for s in present) / len(present) if present else 0.0


def expected_cost(y_true: Labels, y_pred: Labels,
                  cost: Mapping[str, Mapping[str, float]], *, default: float = 1.0) -> float:
    """Mean C[y_i, yhat_i]: 0 correct, 1 recoverable, 5 wrong advice, 50 safety miss."""
    if not y_true:
        return 0.0
    total = 0.0
    for t, p in zip(y_true, y_pred):
        row = cost.get(t, {})
        total += row.get(p, 0.0 if t == p else default)
    return total / len(y_true)


def ece(confidences: Sequence[float], correct: Sequence[bool], *, bins: int = 10) -> float:
    """Expected calibration error -- router thresholds rely on calibrated scores."""
    if not confidences:
        return 0.0
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences)
               if (c > lo or (b == 0 and c >= lo)) and c <= hi]
        if not idx:
            continue
        acc = sum(1 for i in idx if correct[i]) / len(idx)
        conf = sum(confidences[i] for i in idx) / len(idx)
        total += len(idx) / n * abs(acc - conf)
    return total


def set_f1(gold: Set[str], pred: Set[str]) -> float:
    """F1 over a set-valued contract field (intents, agri terms)."""
    if not gold and not pred:
        return 1.0
    tp = len(gold & pred)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int], *, levels: int = 0) -> float:
    """Ordinal agreement -- severity estimates and router tier vs oracle tier."""
    if not a:
        return 0.0
    k = levels or (max(max(a), max(b)) + 1)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[x][y] += 1
    n = float(len(a))
    hist_a = [sum(observed[i]) for i in range(k)]
    hist_b = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / float((k - 1) ** 2) if k > 1 else 0.0
            num += weight * observed[i][j]
            den += weight * hist_a[i] * hist_b[j] / n
    return 1 - num / den if den else 1.0
