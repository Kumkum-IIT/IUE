"""Shared result types and bootstrap plumbing for the module scorers.

Every headline number carries a 95% bootstrap CI and the n it was computed on,
and slices below MIN_RELIABLE_SLICE_N are flagged as directional only
(doc: Evaluation methodology -> Statistical rigor).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .slices import MIN_RELIABLE_SLICE_N
from .stats import bootstrap_ci

NAN = float("nan")


@dataclass
class Metric:
    name: str
    value: float
    n: int
    target: Optional[float] = None
    direction: str = "max"           # "max": higher is better; "min": lower is better
    ci: Tuple[float, float] = (NAN, NAN)
    gate: Optional[str] = None       # floor | regression | parity | latency | soft
    note: str = ""

    @property
    def directional_only(self) -> bool:
        return self.n < MIN_RELIABLE_SLICE_N

    def meets_target(self) -> Optional[bool]:
        if self.target is None or math.isnan(self.value):
            return None
        return self.value >= self.target if self.direction == "max" else self.value <= self.target

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "value": self.value, "n": self.n, "target": self.target,
            "direction": self.direction, "ci_lo": self.ci[0], "ci_hi": self.ci[1],
            "gate": self.gate, "note": self.note,
            "meets_target": self.meets_target(),
            "directional_only": self.directional_only,
        }


@dataclass
class ModuleReport:
    module: str
    headline: str
    metrics: List[Metric] = field(default_factory=list)
    # slice key -> slice value -> metrics
    slices: Dict[str, Dict[str, List[Metric]]] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> Optional[Metric]:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None

    def slice_metric(self, key: str, value: str, name: str) -> Optional[Metric]:
        for metric in self.slices.get(key, {}).get(value, []):
            if metric.name == name:
                return metric
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.module,
            "headline": self.headline,
            "metrics": [m.to_dict() for m in self.metrics],
            "slices": {k: {v: [m.to_dict() for m in ms] for v, ms in vs.items()}
                       for k, vs in self.slices.items()},
            "extras": self.extras,
        }


def ratio(records: Sequence[Tuple[float, float]]) -> float:
    """Pooled numerator/denominator ratio -- the corpus-level form of KER, CER, FEM."""
    num = sum(r[0] for r in records)
    den = sum(r[1] for r in records)
    return num / den if den else NAN


def rate(flags: Sequence[bool]) -> float:
    return (sum(1 for f in flags if f) / len(flags)) if flags else NAN


def make_metric(name: str, records: Sequence, metric_fn: Callable[[Sequence], float],
                *, target: Optional[float] = None, direction: str = "max",
                gate: Optional[str] = None, resamples: int = 400, seed: int = 20261113,
                note: str = "", with_ci: bool = True) -> Metric:
    """Score `records` and attach a bootstrap CI.

    `records` are per-item contributions (bools, or (num, den) pairs), never raw
    items: resampling cheap tuples is what keeps 1,000 resamples affordable.
    """
    if not records:
        return Metric(name=name, value=NAN, n=0, target=target, direction=direction,
                      gate=gate, note=note or "no items")
    if with_ci:
        value, lo, hi = bootstrap_ci(records, metric_fn, resamples=resamples, seed=seed)
    else:
        value, lo, hi = metric_fn(records), NAN, NAN
    note_parts = [note] if note else []
    if len(records) < MIN_RELIABLE_SLICE_N:
        note_parts.append("n<%d: directional only" % MIN_RELIABLE_SLICE_N)
    return Metric(name=name, value=value, n=len(records), target=target, direction=direction,
                  ci=(lo, hi), gate=gate, note="; ".join(note_parts))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return NAN
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[idx]


@dataclass
class Runs:
    """One corpus scored twice (doc: Isolated vs in-situ scoring).

    isolated = gold upstream labels (the module's own capability)
    in_situ  = live upstream predictions (what users actually get)
    The gap between them is the cascade loss, reported next to the module score.
    """
    in_situ: Dict[str, Any] = field(default_factory=dict)
    isolated: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalContext:
    """Everything a scorer needs besides the items and the runs."""
    lexicon: Any = None
    engine: Any = None
    cost_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)
    resamples: int = 400
    seed: int = 20261113
    slice_keys: Tuple[str, ...] = ("lang", "script", "code_mix", "quality", "length",
                                   "channel", "region", "device", "user_type", "season")
