"""Rendering: a terminal summary and a markdown evaluation report."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .modules import HEADLINES
from .runner import RunResult
from .scoring import Metric

CHECK = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "skip": "skip"}


def _fmt(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    return ("%." + str(digits) + "f") % value


def _metric_row(metric: Metric) -> List[str]:
    status = metric.meets_target()
    mark = "-" if status is None else ("ok" if status else "MISS")
    ci = "" if math.isnan(metric.ci[0]) else "[%s, %s]" % (_fmt(metric.ci[0]), _fmt(metric.ci[1]))
    return [metric.name, _fmt(metric.value), ci, _fmt(metric.target), metric.direction,
            str(metric.n), metric.gate or "-", mark, metric.note]


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "_no rows_\n"
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |")
    return "\n".join(out) + "\n"


def summary(result: RunResult) -> str:
    """Short terminal summary: headline per module, then the gate verdict."""
    lines = ["", "IUE evaluation -- %s suite (%s, %.1fs)" % (result.suite, result.started_at,
                                                             result.duration_s),
             "corpus: %d items | contract v%s | normalizer v%s | lexicon v%s"
             % (result.corpus["items"], result.versions["contract"],
                result.versions["normalizer"], result.versions["lexicon"]), ""]
    lines.append("%-12s %-28s %10s %10s  %s" % ("MODULE", "HEADLINE METRIC", "VALUE",
                                                "TARGET", "STATUS"))
    for report in result.reports:
        metric = report.get(report.headline)
        if metric is None:
            continue
        status = metric.meets_target()
        lines.append("%-12s %-28s %10s %10s  %s"
                     % (report.module, metric.name[:28], _fmt(metric.value),
                        _fmt(metric.target),
                        "-" if status is None else ("ok" if status else "MISS")))
    if result.gates:
        failed, warned = result.gates.failed, result.gates.warnings
        lines += ["", "gates: %d failed, %d warnings, %d total"
                  % (len(failed), len(warned), len(result.gates.outcomes))]
        for outcome in failed[:12]:
            lines.append("  FAIL [%s] %s.%s = %s (ref %s) %s"
                         % (outcome.gate, outcome.module, outcome.metric,
                            _fmt(outcome.value), _fmt(outcome.reference), outcome.detail))
        if len(failed) > 12:
            lines.append("  ... and %d more" % (len(failed) - 12))
    if result.ablation:
        lines += ["", "oracle ablation (ranked by headroom):"]
        for module, headroom in result.ablation["ranked_by_headroom"][:5]:
            lines.append("  %-12s %+6.2f pts" % (module, headroom))
    lines.append("")
    return "\n".join(lines)


def markdown(result: RunResult) -> str:
    """The full report: per-module tables, slices, system-level, gates."""
    out: List[str] = []
    out.append("# IUE evaluation report -- %s suite\n" % result.suite)
    out.append("Run %s - %d items - harness v%s, contract v%s, normalizer v%s, lexicon v%s.\n"
               % (result.started_at, result.corpus["items"], result.versions["harness"],
                  result.versions["contract"], result.versions["normalizer"],
                  result.versions["lexicon"]))
    verdict = "PASS" if (result.gates and result.gates.passed) else "FAIL"
    out.append("**Release gate verdict: %s** (%d failing, %d warnings).\n"
               % (verdict, len(result.gates.failed) if result.gates else 0,
                  len(result.gates.warnings) if result.gates else 0))
    out.append("> All targets are proposed starting points. Re-baseline them after the "
               "first full evaluation run. The demo corpus is synthetic and must never be "
               "reported as a headline number.\n")

    # Headlines
    out.append("## Headline metrics\n")
    rows = []
    for report in result.reports:
        metric = report.get(report.headline)
        if metric is None:
            continue
        status = metric.meets_target()
        rows.append([report.module, HEADLINES.get(report.module, ""), metric.name,
                     _fmt(metric.value), _fmt(metric.target),
                     "-" if status is None else ("ok" if status else "MISS"), str(metric.n)])
    out.append(_table(["Module", "Headline", "Metric", "Value", "Target", "Status", "n"], rows))

    # Gates
    if result.gates:
        out.append("\n## Release gates\n")
        gate_rows = [[CHECK[o.status], o.gate, o.module, o.metric, _fmt(o.value),
                      _fmt(o.reference), o.detail]
                     for o in result.gates.outcomes if o.status in ("fail", "warn")]
        out.append(_table(["Status", "Gate", "Module", "Metric", "Value", "Reference", "Detail"],
                          gate_rows) if gate_rows else "_All gates passed._\n")

    # Per module
    out.append("\n## Modules\n")
    for report in result.reports:
        out.append("\n### %s\n" % report.module)
        out.append(_table(["Metric", "Value", "95% CI", "Target", "Dir", "n", "Gate",
                           "Status", "Note"],
                          [_metric_row(m) for m in report.metrics]))
        for key, buckets in report.slices.items():
            rows = []
            for value, metrics in buckets.items():
                for metric in metrics:
                    rows.append([value, metric.name, _fmt(metric.value), str(metric.n),
                                 _fmt(metric.target),
                                 "directional" if metric.directional_only else ""])
            if rows:
                out.append("\n**Slice: %s**\n" % key)
                out.append(_table(["Value", "Metric", "Score", "n", "Target", "Flag"], rows))
        if report.extras:
            out.append("\n<details><summary>%s extras</summary>\n\n```json\n%s\n```\n</details>\n"
                       % (report.module, _json(report.extras)))

    # System level
    if result.system:
        out.append("\n## System-level evaluation\n")
        scorecard = result.system.get("contract_scorecard", {})
        out.append("\n### Per-field contract scorecard\n")
        out.append(_table(["Contract field", "Scoring", "Score", "n"],
                          [[f, v["scoring"], _fmt(v["score"]), str(v["n"])]
                           for f, v in scorecard.items() if v["n"]]))
        latency = result.system.get("latency", {})
        out.append("\n### Latency budget\n")
        out.append(_table(["Stage", "p50 ms", "p95 ms", "p99 ms", "Budget p95", "Within",
                           "Cost / 1k req"],
                          [[stage, _fmt(v["p50"], 1), _fmt(v["p95"], 1), _fmt(v["p99"], 1),
                            _fmt(v["budget_p95"], 1),
                            "-" if v["within_budget"] is None else ("yes" if v["within_budget"] else "NO"),
                            "$%s" % _fmt(v["cost_per_1k_usd"], 2)]
                           for stage, v in latency.get("stages", {}).items()]))
        out.append(_table(["Channel total", "p95 ms", "Budget", "Within", "n"],
                          [[channel, _fmt(v["p95"], 1), _fmt(v["budget"], 1),
                            "yes" if v["within_budget"] else "NO", str(v["n"])]
                           for channel, v in latency.get("totals", {}).items()]))
        out.append("\n### Drift monitoring\n")
        out.append(_table(["Distribution", "PSI", "chi2 p", "Alert"],
                          [[name, _fmt(v["psi"]), _fmt(v["chi2_p_value"]),
                            "ALERT" if v["alert"] else "-"]
                           for name, v in result.system.get("drift", {}).items()
                           if isinstance(v, dict) and "psi" in v]))

    # Ablation
    if result.ablation:
        out.append("\n## Oracle ablation\n")
        out.append(_table(["Configuration", "Scored on", "Baseline on that set",
                           "End-to-end acceptable", "Headroom (pts)",
                           "95% CI (pts)", "n", "McNemar p"],
                          [[r["configuration"], r.get("subset", "full corpus"),
                            _fmt(r.get("baseline_on_subset")), _fmt(r["acceptable"]),
                            _fmt(r.get("headroom_pts"), 2),
                            ("[%s, %s]" % (_fmt(r["ci_pts"][0], 2), _fmt(r["ci_pts"][1], 2)))
                            if r.get("ci_pts") else "",
                            str(r["n"]), _fmt(r.get("p_value"), 4)]
                           for r in result.ablation["rows"]]))
        out.append("\n**Ranked by headroom:** %s\n"
                   % ", ".join("%s %+.2f pts" % (m, h)
                               for m, h in result.ablation["ranked_by_headroom"]))
        out.append("\nTotal IUE cost (all gold - baseline): %.2f pts. %s\n"
                   % (result.ablation["total_iue_cost_pts"], result.ablation["reading"]))
        out.append("\n### Error attribution (first failing module)\n")
        total = sum(result.ablation["error_attribution"].values()) or 1
        out.append(_table(["First failing module", "Failures", "Share"],
                          [[module, str(count), "%.1f%%" % (100.0 * count / total)]
                           for module, count in result.ablation["error_attribution"].items()]))

    # Corpus governance
    out.append("\n## Corpus\n")
    out.append(_table(["Property", "Value"],
                      [["items", str(result.corpus["items"])],
                       ["by dataset", _inline(result.corpus["by_dataset"])],
                       ["by channel", _inline(result.corpus["by_channel"])],
                       ["by language", _inline(result.corpus["by_language"])],
                       ["duplicate surfaces across splits",
                        str(result.corpus["leakage"]["duplicate_surfaces"])],
                       ["n for +-3 pts at 95% conf",
                        str(result.corpus["min_slice_n_for_pm3pts"])],
                       ["source", result.corpus["source"]]]))
    return "\n".join(out)


def _inline(mapping: Dict[str, int]) -> str:
    return ", ".join("%s %d" % (k, v) for k, v in mapping.items())


def _json(value: Any) -> str:
    import json
    return json.dumps(value, indent=2, default=str, ensure_ascii=False)[:4000]
