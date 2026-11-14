"""Command line entry point.

  python -m iue_eval run --suite fast|full      score, gate, write reports
  python -m iue_eval ablation                   oracle ablation only
  python -m iue_eval gate --baseline <run.json> re-gate a stored run
  python -m iue_eval data --out data/golden     freeze the demo corpus to JSONL
  python -m iue_eval contract                   print and validate a sample contract

Exit code is 1 when a blocking gate fails, so CI can use it directly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from .ablation import run as run_ablation
from .contract import validate as validate_contract
from .dataset import save_jsonl
from .demo_data import build as build_demo_corpus
from .gates import evaluate as evaluate_gates, load_config
from .lexicon import load as load_lexicon
from .pipeline import MockIUE, PipelineConfig
from .report import markdown, summary
from .runner import ROOT, load_corpus, run_suite

REPORTS = ROOT / "reports"


def _write(result, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    (out_dir / ("%s.json" % name)).write_text(json.dumps(payload, indent=2, default=str),
                                              encoding="utf-8")
    (out_dir / ("%s.md" % name)).write_text(markdown(result), encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> int:
    config = PipelineConfig(seed=args.seed, read_stage1=not args.no_stage1_injection)
    if args.complexity_thresholds:
        low, high = (float(v) for v in args.complexity_thresholds.split(","))
        config.complexity_thresholds = (low, high)
    result = run_suite(suite=args.suite, corpus_path=Path(args.corpus) if args.corpus else None,
                       baseline_path=Path(args.baseline) if args.baseline else None,
                       seed=args.seed, resamples=args.resamples, config=config)
    print(summary(result))
    name = args.name or ("run-%s-%s" % (args.suite, result.started_at.replace(":", "")))
    _write(result, Path(args.out), name)
    print("wrote %s/%s.{json,md}" % (args.out, name))
    if args.save_baseline:
        Path(args.save_baseline).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_baseline).write_text(json.dumps(result.to_dict(), indent=2, default=str),
                                            encoding="utf-8")
        print("saved baseline to %s" % args.save_baseline)
    return 0 if (result.gates and result.gates.passed) else 1


def cmd_ablation(args: argparse.Namespace) -> int:
    items = load_corpus(Path(args.corpus) if args.corpus else None, seed=args.seed)[: args.limit]
    engine = MockIUE(PipelineConfig(seed=args.seed), lexicon=load_lexicon())
    result = run_ablation(items, engine, resamples=args.resamples, seed=args.seed)
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    stored = json.loads(Path(args.run).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
    # Re-gating a stored run compares stored metric values, so the reports are
    # rebuilt as lightweight shells carrying the same metrics.
    from .scoring import Metric, ModuleReport
    reports = []
    for module in stored["modules"]:
        report = ModuleReport(module=module["module"], headline=module["headline"])
        for metric in module["metrics"]:
            report.metrics.append(Metric(
                name=metric["name"], value=metric["value"], n=metric["n"],
                target=metric["target"], direction=metric["direction"],
                ci=(metric["ci_lo"], metric["ci_hi"]), gate=metric["gate"],
                note=metric["note"]))
        for key, buckets in module.get("slices", {}).items():
            report.slices[key] = {
                value: [Metric(name=m["name"], value=m["value"], n=m["n"], target=m["target"],
                               direction=m["direction"], ci=(m["ci_lo"], m["ci_hi"]),
                               gate=m["gate"], note=m["note"]) for m in metrics]
                for value, metrics in buckets.items()}
        reports.append(report)
    result = evaluate_gates(reports, baseline=baseline, config=load_config())
    print(json.dumps(result.to_dict(), indent=2))
    print("\n%d failing, %d warnings" % (len(result.failed), len(result.warnings)))
    return 0 if result.passed else 1


def cmd_data(args: argparse.Namespace) -> int:
    items = build_demo_corpus(seed=args.seed)
    out_dir = Path(args.out)
    by_set = {}
    for item in items:
        by_set.setdefault(item.dataset, []).append(item)
    for name, bucket in by_set.items():
        save_jsonl(bucket, out_dir / ("%s.jsonl" % name))
        print("%-10s %5d items -> %s" % (name, len(bucket), out_dir / ("%s.jsonl" % name)))
    return 0


def cmd_contract(args: argparse.Namespace) -> int:
    items = load_corpus(None, seed=args.seed)
    engine = MockIUE(PipelineConfig(seed=args.seed), lexicon=load_lexicon())
    item = next(i for i in items if i.channel == "voice")
    payload = engine.run(item).to_dict()
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    problems = validate_contract(payload)
    print("\nvalidation: %s" % ("ok" if not problems else "; ".join(problems)))
    return 0 if not problems else 1


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="iue_eval",
                                     description="Evaluation harness for the Input "
                                                 "Understanding Engine (v%s)" % __version__)
    parser.add_argument("--seed", type=int, default=20261113)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score every module, apply release gates, write reports")
    run.add_argument("--suite", choices=("fast", "full"), default="full")
    run.add_argument("--corpus", help="JSONL corpus (defaults to the demo generator)")
    run.add_argument("--baseline", help="stored run to compare regressions against")
    run.add_argument("--save-baseline", help="write this run as the new baseline")
    run.add_argument("--out", default=str(REPORTS))
    run.add_argument("--name", help="report file name")
    run.add_argument("--resamples", type=int, default=400, help="bootstrap resamples")
    run.add_argument("--complexity-thresholds", metavar="LOW,HIGH",
                     help="router thresholds, e.g. the operating point the frontier "
                          "recommends (complexity.extras.frontier)")
    run.add_argument("--no-stage1-injection", action="store_true",
                     help="injection detector does NOT read OCR/vision text (placement test)")
    run.set_defaults(func=cmd_run)

    abl = sub.add_parser("ablation", help="oracle ablation: rank modules by headroom")
    abl.add_argument("--corpus")
    abl.add_argument("--limit", type=int, default=1000)
    abl.add_argument("--resamples", type=int, default=300)
    abl.set_defaults(func=cmd_ablation)

    gate = sub.add_parser("gate", help="re-apply gates to a stored run")
    gate.add_argument("run")
    gate.add_argument("--baseline")
    gate.set_defaults(func=cmd_gate)

    data = sub.add_parser("data", help="freeze the demo corpus to JSONL")
    data.add_argument("--out", default=str(ROOT / "data" / "golden"))
    data.set_defaults(func=cmd_data)

    contract = sub.add_parser("contract", help="print and validate one contract object")
    contract.set_defaults(func=cmd_contract)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
