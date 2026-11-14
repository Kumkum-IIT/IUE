"""CI release gates (doc: Operationalization -> CI release gates).

  blocking floor  metric below an absolute floor on any critical slice -> fail
  regression      drop > 1 pt with non-overlapping 95% CI vs production -> fail
  parity          worst-language score more than 5 pts below best -> fail
  latency         p95 above budget by > 10% -> fail
  soft            any other slice regresses -> warn, needs owner sign-off

Gating fires only on pre-registered critical slices: with 10 slices x 9 modules,
some cells regress by chance.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .scoring import Metric, ModuleReport
from .stats import ci_overlap

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "data" / "gates.json"

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"


@dataclass
class GateOutcome:
    gate: str                 # floor | regression | parity | latency | soft
    module: str
    metric: str
    status: str
    value: float
    reference: Optional[float] = None
    detail: str = ""
    blocking: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class GateResult:
    outcomes: List[GateOutcome] = field(default_factory=list)

    @property
    def failed(self) -> List[GateOutcome]:
        return [o for o in self.outcomes if o.status == FAIL]

    @property
    def warnings(self) -> List[GateOutcome]:
        return [o for o in self.outcomes if o.status == WARN]

    @property
    def passed(self) -> bool:
        return not self.failed

    def to_dict(self) -> Dict[str, Any]:
        return {"passed": self.passed,
                "failed": len(self.failed), "warned": len(self.warnings),
                "outcomes": [o.to_dict() for o in self.outcomes]}


def load_config(path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_worse(metric: Metric, value: float, reference: float, tolerance: float) -> bool:
    """A drop of more than `tolerance` points, in the metric's own direction."""
    if math.isnan(value) or math.isnan(reference):
        return False
    delta = (reference - value) if metric.direction == "max" else (value - reference)
    return delta * 100 > tolerance


def evaluate(reports: Sequence[ModuleReport], *,
             baseline: Optional[Dict[str, Any]] = None,
             config: Optional[Dict[str, Any]] = None) -> GateResult:
    config = config or load_config()
    overrides = config.get("overrides", {})
    result = GateResult()
    baseline_metrics = _flatten_baseline(baseline) if baseline else {}

    for report in reports:
        for metric in report.metrics:
            key = "%s.%s" % (report.module, metric.name)
            target = overrides.get(key, metric.target)

            if metric.gate == "floor":
                status = PASS
                detail = ""
                if target is None or math.isnan(metric.value):
                    status, detail = SKIP, "no target or no items"
                elif not _meets(metric, target):
                    status, detail = FAIL, "below absolute floor"
                result.outcomes.append(GateOutcome(
                    gate="floor", module=report.module, metric=metric.name, status=status,
                    value=metric.value, reference=target, detail=detail))

            elif metric.gate == "latency":
                tolerance = config.get("latency_tolerance_pct", 10.0) / 100.0
                budget = target
                if budget is None or math.isnan(metric.value):
                    status, detail = SKIP, "no budget"
                elif metric.value > budget * (1 + tolerance):
                    status, detail = FAIL, "p95 above budget by more than %.0f%%" % (tolerance * 100)
                else:
                    status, detail = PASS, ""
                result.outcomes.append(GateOutcome(
                    gate="latency", module=report.module, metric=metric.name, status=status,
                    value=metric.value, reference=budget, detail=detail))

            elif metric.gate == "parity":
                max_gap = config.get("parity_max_gap_pts", 5.0) / 100.0
                if math.isnan(metric.value):
                    status, detail = SKIP, "no items"
                elif metric.value > max_gap:
                    status, detail = FAIL, "worst language %.1f pts below best (%s)" % (
                        metric.value * 100, metric.note)
                else:
                    status, detail = PASS, metric.note
                result.outcomes.append(GateOutcome(
                    gate="parity", module=report.module, metric=metric.name, status=status,
                    value=metric.value, reference=max_gap, detail=detail))

            elif metric.gate in ("regression", "soft"):
                blocking = metric.gate == "regression"
                reference = baseline_metrics.get(key)
                if reference is None:
                    # No production baseline yet: fall back to the proposed target,
                    # and say so rather than reporting a pass that means nothing.
                    if target is None or math.isnan(metric.value):
                        status, detail = SKIP, "no baseline, no target"
                    elif _meets(metric, target):
                        status, detail = PASS, "no baseline; compared against proposed target"
                    else:
                        status, detail = (FAIL if blocking else WARN), \
                            "no baseline; below proposed target"
                    result.outcomes.append(GateOutcome(
                        gate=metric.gate, module=report.module, metric=metric.name,
                        status=status, value=metric.value, reference=target,
                        detail=detail, blocking=blocking))
                    continue
                tolerance = config.get("regression_tolerance_pts", 1.0)
                worse = _is_worse(metric, metric.value, reference["value"], tolerance)
                overlapping = ci_overlap(metric.ci, (reference["ci_lo"], reference["ci_hi"]))
                if worse and not overlapping:
                    status = FAIL if blocking else WARN
                    detail = "drop > %.1f pt with non-overlapping 95%% CI" % tolerance
                elif worse:
                    status, detail = WARN, "drop > %.1f pt but CIs overlap: not a regression" % tolerance
                else:
                    status, detail = PASS, ""
                result.outcomes.append(GateOutcome(
                    gate=metric.gate, module=report.module, metric=metric.name, status=status,
                    value=metric.value, reference=reference["value"], detail=detail,
                    blocking=blocking))

    # Pre-registered critical-slice floors.
    by_module = {r.module: r for r in reports}
    for spec in config.get("critical_slice_floors", []):
        report = by_module.get(spec["module"])
        slice_key, slice_value = spec["slice"]
        metric = report.slice_metric(slice_key, slice_value, spec["metric"]) if report else None
        if metric is None or math.isnan(metric.value):
            result.outcomes.append(GateOutcome(
                gate="floor", module=spec["module"],
                metric="%s[%s=%s]" % (spec["metric"], slice_key, slice_value),
                status=SKIP, value=float("nan"), reference=spec["floor"],
                detail="slice not present in this run"))
            continue
        ok = (metric.value >= spec["floor"] if spec.get("direction", "max") == "max"
              else metric.value <= spec["floor"])
        detail = "critical slice"
        if metric.directional_only:
            detail += "; n=%d below reliable size" % metric.n
        result.outcomes.append(GateOutcome(
            gate="floor", module=spec["module"],
            metric="%s[%s=%s]" % (spec["metric"], slice_key, slice_value),
            status=PASS if ok else FAIL, value=metric.value, reference=spec["floor"],
            detail=detail))
    return result


def _meets(metric: Metric, target: float) -> bool:
    return metric.value >= target if metric.direction == "max" else metric.value <= target


def _flatten_baseline(baseline: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Pull {module.metric: {value, ci_lo, ci_hi}} out of a stored run."""
    out: Dict[str, Dict[str, float]] = {}
    for module in baseline.get("modules", []):
        for metric in module.get("metrics", []):
            out["%s.%s" % (module["module"], metric["name"])] = {
                "value": metric["value"],
                "ci_lo": metric.get("ci_lo", float("nan")),
                "ci_hi": metric.get("ci_hi", float("nan")),
            }
    return out
