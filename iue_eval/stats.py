"""Statistical rigor helpers (doc: Evaluation methodology -> Statistical rigor).

A difference whose 95% CIs overlap is not a regression; model A vs B is compared
on the same items; slices below ~100 items are directional only.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

Metric = Callable[[Sequence], float]


def bootstrap_ci(
    items: Sequence,
    metric: Metric,
    *,
    resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261113,
) -> Tuple[float, float, float]:
    """Return (point_estimate, lo, hi) with a percentile bootstrap CI."""
    point = metric(items)
    n = len(items)
    if n < 2:
        return point, float("nan"), float("nan")
    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(resamples):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        try:
            draws.append(metric(sample))
        except ZeroDivisionError:
            continue
    if not draws:
        return point, float("nan"), float("nan")
    draws.sort()
    lo = draws[max(0, int(math.floor((alpha / 2) * len(draws))))]
    hi = draws[min(len(draws) - 1, int(math.ceil((1 - alpha / 2) * len(draws))) - 1)]
    return point, lo, hi


def paired_bootstrap(
    items_a: Sequence,
    items_b: Sequence,
    metric: Metric,
    *,
    resamples: int = 1000,
    seed: int = 20261113,
) -> Dict[str, float]:
    """Paired bootstrap on the same items: used for WER/CER model comparisons."""
    if len(items_a) != len(items_b):
        raise ValueError("paired comparison needs the same items in both runs")
    n = len(items_a)
    rng = random.Random(seed)
    observed = metric(items_b) - metric(items_a)
    deltas: List[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(metric([items_b[i] for i in idx]) - metric([items_a[i] for i in idx]))
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    worse = sum(1 for d in deltas if (d <= 0) == (observed > 0))
    return {"delta": observed, "lo": lo, "hi": hi, "p_value": 2.0 * worse / len(deltas)}


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Dict[str, float]:
    """McNemar's test for two classifiers scored on the same items."""
    if len(correct_a) != len(correct_b):
        raise ValueError("McNemar needs paired outcomes")
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, cc in zip(correct_a, correct_b) if not a and cc)
    if b + c == 0:
        return {"b": 0.0, "c": 0.0, "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / float(b + c)  # continuity-corrected
    p = math.erfc(math.sqrt(chi2 / 2.0))  # 1 dof survival function
    return {"b": float(b), "c": float(c), "chi2": chi2, "p_value": p}


def ci_overlap(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """True when two 95% intervals overlap -- i.e. not a significant difference."""
    (a_lo, a_hi), (b_lo, b_hi) = a, b
    if any(math.isnan(v) for v in (a_lo, a_hi, b_lo, b_hi)):
        return True
    return not (a_hi < b_lo or b_hi < a_lo)


def psi(expected: Sequence[str], actual: Sequence[str], *, eps: float = 1e-6) -> float:
    """Population stability index over a categorical distribution.

    Drift alert threshold in the doc: PSI > 0.2.
    """
    keys = set(expected) | set(actual)
    total_e, total_a = max(len(expected), 1), max(len(actual), 1)
    score = 0.0
    for key in keys:
        pe = expected.count(key) / total_e or eps
        pa = actual.count(key) / total_a or eps
        score += (pa - pe) * math.log(pa / pe)
    return score


def chi_square(reference: Sequence[str], current: Sequence[str]) -> Dict[str, float]:
    """Two-sample chi-square test of homogeneity over a categorical distribution.

    Both weeks are samples, so the reference proportions are not known exactly.
    A one-sample goodness-of-fit test here would treat last week's counts as
    truth and flag ordinary sampling noise as drift.
    """
    keys = sorted(set(reference) | set(current))
    n_ref, n_cur = len(reference), len(current)
    total = n_ref + n_cur
    if not keys or total == 0:
        return {"chi2": 0.0, "dof": 1.0, "p_value": 1.0}
    stat = 0.0
    for key in keys:
        obs_ref, obs_cur = reference.count(key), current.count(key)
        col_total = obs_ref + obs_cur
        exp_ref = col_total * n_ref / total
        exp_cur = col_total * n_cur / total
        if exp_ref > 0:
            stat += (obs_ref - exp_ref) ** 2 / exp_ref
        if exp_cur > 0:
            stat += (obs_cur - exp_cur) ** 2 / exp_cur
    dof = max(len(keys) - 1, 1)
    # Wilson-Hilferty approximation to the chi-square survival function.
    z = ((stat / dof) ** (1.0 / 3.0) - (1 - 2.0 / (9 * dof))) / math.sqrt(2.0 / (9 * dof))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return {"chi2": stat, "dof": float(dof), "p_value": p}
