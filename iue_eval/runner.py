"""Orchestration: build the corpus, run the pipeline twice, score, gate, report.

Two suites, matching the doc's CI policy:
  fast  golden sets for the high-risk modules, ~every pull request
  full  every module + system-level evaluation + oracle ablation, nightly and
        before every release
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import CONTRACT_VERSION, NORMALIZER_VERSION, __version__
from .ablation import run as run_ablation
from .dataset import EvalItem, leakage_report, load_jsonl
from .demo_data import build as build_demo_corpus
from .gates import GateResult, evaluate as evaluate_gates, load_config
from .lexicon import LEXICON_VERSION, load as load_lexicon
from .modules import HEADLINES, SCORERS
from .pipeline import MockIUE, PipelineConfig
from .scoring import EvalContext, ModuleReport, Runs
from .slices import sample_size_for
from .system import drift, latency_budget, per_field_scorecard, seasonal_shift

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COST_MATRIX = ROOT / "data" / "cost_matrix_intent.json"


@dataclass
class RunResult:
    suite: str
    started_at: str
    reports: List[ModuleReport] = field(default_factory=list)
    gates: Optional[GateResult] = None
    ablation: Optional[Dict[str, Any]] = None
    system: Dict[str, Any] = field(default_factory=dict)
    corpus: Dict[str, Any] = field(default_factory=dict)
    versions: Dict[str, str] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite": self.suite,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "versions": self.versions,
            "corpus": self.corpus,
            "modules": [r.to_dict() for r in self.reports],
            "headlines": {r.module: {"metric": r.headline,
                                     "description": HEADLINES.get(r.module, ""),
                                     "value": (r.get(r.headline).value
                                               if r.get(r.headline) else None)}
                          for r in self.reports},
            "system": self.system,
            "ablation": self.ablation,
            "gates": self.gates.to_dict() if self.gates else None,
        }


def load_corpus(path: Optional[Path] = None, seed: int = 20261113) -> List[EvalItem]:
    """Load a frozen corpus from JSONL, or fall back to the demo generator."""
    if path and Path(path).exists():
        return load_jsonl(Path(path))
    return build_demo_corpus(seed=seed)


def run_suite(*, suite: str = "full", corpus_path: Optional[Path] = None,
              baseline_path: Optional[Path] = None, seed: int = 20261113,
              resamples: int = 400, config: Optional[PipelineConfig] = None,
              ablation_sample: int = 1000) -> RunResult:
    started = time.time()
    result = RunResult(suite=suite,
                       started_at=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()))
    result.versions = {
        "harness": __version__, "contract": CONTRACT_VERSION,
        "normalizer": NORMALIZER_VERSION, "lexicon": LEXICON_VERSION,
    }

    items = load_corpus(corpus_path, seed=seed)
    lexicon = load_lexicon()
    engine = MockIUE(config or PipelineConfig(seed=seed), lexicon=lexicon)

    # Every module is scored twice: isolated (gold upstream) and in-situ (live).
    runs = Runs(
        in_situ={i.id: engine.run(i, mode="in_situ") for i in items},
        isolated={i.id: engine.run(i, mode="isolated", gold_modules=("asr",)) for i in items},
    )

    with open(DEFAULT_COST_MATRIX, "r", encoding="utf-8") as handle:
        cost_matrix = json.load(handle)["matrix"]
    ctx = EvalContext(lexicon=lexicon, engine=engine, cost_matrix=cost_matrix,
                      resamples=resamples, seed=seed)

    gate_config = load_config()
    modules = (gate_config["fast_suite_modules"] if suite == "fast" else list(SCORERS))
    result.reports = [SCORERS[name](items, runs, ctx) for name in modules]

    result.corpus = {
        "items": len(items),
        "by_dataset": _count(items, lambda i: i.dataset),
        "by_channel": _count(items, lambda i: i.channel),
        "by_language": _count(items, lambda i: i.slices.get("lang", "?")),
        "leakage": leakage_report(items),
        "min_slice_n_for_pm3pts": sample_size_for(0.03),
        "source": str(corpus_path) if corpus_path else "demo_data.build() -- synthetic, "
                                                       "never a headline number",
    }

    if suite == "full":
        result.system = {
            "contract_scorecard": per_field_scorecard(items, runs.in_situ, lexicon),
            "latency": latency_budget(items, runs.in_situ),
            # Two checks: a balanced week (should stay quiet) and a simulated
            # seasonal shift (should alert). A monitor that only ever fires, or
            # never fires, tells you nothing. The split is randomized because the
            # corpus is generated in blocks -- an every-other-item split would
            # separate paired items and look like drift on its own.
            "drift": drift(*_split(items, seed), outputs=runs.in_situ),
            "drift_seasonal_shift": drift(_split(items, seed)[0],
                                          seasonal_shift(_split(items, seed)[1], seed),
                                          outputs=runs.in_situ),
        }
        # Stratified by channel: the first N items of a generated corpus are all
        # one kind, which would hide whole modules from the ablation.
        sample = _stratified_sample(items, ablation_sample, seed)
        result.ablation = run_ablation(sample, engine, resamples=min(resamples, 300), seed=seed)

    baseline = None
    if baseline_path and Path(baseline_path).exists():
        with open(baseline_path, "r", encoding="utf-8") as handle:
            baseline = json.load(handle)
    result.gates = evaluate_gates(result.reports, baseline=baseline, config=gate_config)
    result.duration_s = time.time() - started
    return result


def _stratified_sample(items: Sequence[EvalItem], size: int, seed: int) -> List[EvalItem]:
    """Proportional sample over channels, so every module is represented."""
    import random
    rng = random.Random(seed)
    by_channel: Dict[str, List[EvalItem]] = {}
    for item in items:
        by_channel.setdefault(item.channel, []).append(item)
    sample: List[EvalItem] = []
    for channel, bucket in sorted(by_channel.items()):
        take = max(1, round(size * len(bucket) / len(items)))
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        sample.extend(shuffled[:take])
    return sample


def _split(items: Sequence[EvalItem], seed: int):
    """Two comparable weeks drawn from the same corpus."""
    import random
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    middle = len(shuffled) // 2
    return shuffled[:middle], shuffled[middle:]


def _count(items: Sequence[EvalItem], key) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        out[key(item)] = out.get(key(item), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
