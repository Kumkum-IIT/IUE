"""Harness-level tests: contract, cascade, gates, ablation, suite run."""
import unittest

from iue_eval.ablation import run as run_ablation
from iue_eval.contract import validate as validate_contract
from iue_eval.dataset import select
from iue_eval.demo_data import build
from iue_eval.downstream import answer_acceptable
from iue_eval.gates import evaluate as evaluate_gates, load_config
from iue_eval.lexicon import load as load_lexicon
from iue_eval.pipeline import MockIUE, PipelineConfig
from iue_eval.runner import run_suite
from iue_eval.scoring import Metric, ModuleReport
from iue_eval.slices import validate as validate_slices

ITEMS = build()
ENGINE = MockIUE(PipelineConfig(), lexicon=load_lexicon())

# One full run, shared by the suite-level tests: four separate runs would triple
# the test time for no extra coverage.
FULL_RUN = run_suite(suite="full", resamples=20)


class TestCorpus(unittest.TestCase):
    def test_every_item_carries_the_full_slice_taxonomy(self):
        offenders = [(i.id, validate_slices(i.slices)) for i in ITEMS if validate_slices(i.slices)]
        self.assertEqual(offenders, [])

    def test_no_surface_leaks_between_dev_and_golden(self):
        from iue_eval.dataset import leakage_report
        report = leakage_report([i for i in ITEMS if i.dataset in ("golden", "dev")])
        self.assertEqual(report["duplicate_surfaces"], 0, report["examples"])

    def test_oracle_tier_matches_tier_acceptability(self):
        order = ("fast", "smart", "deep")
        for item in ITEMS:
            if not item.oracle_tier or not item.tier_acceptable:
                continue
            cheapest = next(t for t in order if item.tier_acceptable.get(t))
            self.assertEqual(cheapest, item.oracle_tier, item.id)


class TestContract(unittest.TestCase):
    def test_contract_objects_validate(self):
        for item in ITEMS[:50]:
            self.assertEqual(validate_contract(ENGINE.run(item).to_dict()), [])

    def test_parallel_stages_are_charged_at_the_group_max(self):
        out = ENGINE.run(next(i for i in ITEMS if i.channel == "voice"))
        out.latency_ms = {"asr": 500.0, "intent": 40.0, "safety": 50.0, "injection": 30.0}
        # intent/safety/injection run as one parallel group: 500 + 50, not 620.
        self.assertAlmostEqual(out.total_latency_ms(), 550.0)


class TestCascade(unittest.TestCase):
    def test_in_situ_is_never_better_than_isolated_on_voice(self):
        voice = [i for i in select(ITEMS, channel="voice") if i.gold_intent_domain][:300]
        isolated = sum(1 for i in voice
                       if ENGINE.run(i, mode="isolated", gold_modules=("asr",))
                       .intents[0].domain == i.gold_intent_domain)
        in_situ = sum(1 for i in voice
                      if ENGINE.run(i).intents[0].domain == i.gold_intent_domain)
        self.assertGreaterEqual(isolated, in_situ)

    def test_gold_substitution_removes_that_module_as_a_failure_cause(self):
        voice = [i for i in select(ITEMS, channel="voice") if i.gold_agri_terms][:100]
        stages = {answer_acceptable(i, ENGINE.run(i, gold_modules=("asr",)))[1] for i in voice}
        self.assertNotIn("asr", stages)


class TestGates(unittest.TestCase):
    def _report(self, value, ci, gate="floor", target=0.9, direction="max"):
        report = ModuleReport(module="safety", headline="recall")
        report.metrics = [Metric(name="recall", value=value, n=500, target=target,
                                 direction=direction, ci=ci, gate=gate)]
        return report

    def test_blocking_floor_fails_below_target(self):
        result = evaluate_gates([self._report(0.80, (0.78, 0.82))], config=load_config())
        self.assertFalse(result.passed)

    def test_overlapping_cis_are_not_a_regression(self):
        baseline = {"modules": [{"module": "safety",
                                 "metrics": [{"name": "recall", "value": 0.95,
                                              "ci_lo": 0.92, "ci_hi": 0.97}]}]}
        report = self._report(0.93, (0.90, 0.96), gate="regression", target=None)
        result = evaluate_gates([report], baseline=baseline, config=load_config())
        outcome = result.outcomes[0]
        self.assertEqual(outcome.status, "warn")
        self.assertIn("CIs overlap", outcome.detail)

    def test_non_overlapping_drop_fails(self):
        baseline = {"modules": [{"module": "safety",
                                 "metrics": [{"name": "recall", "value": 0.95,
                                              "ci_lo": 0.94, "ci_hi": 0.96}]}]}
        report = self._report(0.90, (0.89, 0.91), gate="regression", target=None)
        result = evaluate_gates([report], baseline=baseline, config=load_config())
        self.assertEqual(result.outcomes[0].status, "fail")


class TestAblation(unittest.TestCase):
    def test_substituting_gold_never_lowers_quality(self):
        for row in FULL_RUN.ablation["rows"]:
            if row.get("headroom_pts") is not None:
                self.assertGreaterEqual(row["headroom_pts"], 0.0, row["configuration"])

    def test_the_bottleneck_modules_have_measurable_headroom(self):
        headroom = dict(FULL_RUN.ablation["ranked_by_headroom"])
        self.assertGreater(headroom["ocr"], 0.0)
        self.assertGreater(headroom["vision"], 0.0)

    def test_all_gold_is_the_ceiling(self):
        rows = {r["configuration"]: r["acceptable"] for r in FULL_RUN.ablation["rows"]}
        self.assertGreaterEqual(rows["All gold"], rows["All predicted (baseline)"])
        self.assertLess(rows["All gold"], 1.0)   # downstream failures remain


class TestSuite(unittest.TestCase):
    def test_fast_suite_produces_headline_metrics(self):
        result = run_suite(suite="fast", resamples=50)
        self.assertEqual(len(result.reports), 5)
        for report in result.reports:
            headline = report.get(report.headline)
            self.assertIsNotNone(headline, report.module)
            self.assertGreater(headline.n, 0)
        self.assertIsNotNone(result.gates)

    def test_every_gated_metric_has_a_reliable_sample(self):
        """No gate fires on a sample too small to support it."""
        result = FULL_RUN
        thin = [(r.module, m.name, m.n) for r in result.reports for m in r.metrics
                if m.gate in ("floor", "regression", "parity", "latency")
                and m.directional_only]
        self.assertEqual(thin, [])

    def test_default_configuration_passes_every_gate(self):
        """The shipped configuration is releasable: no weak mock, no failing gate."""
        self.assertEqual([(o.module, o.metric, o.detail)
                          for o in FULL_RUN.gates.failed], [])

    def test_a_misconfigured_router_is_caught(self):
        """The gates still have teeth: bad thresholds must breach the floor."""
        from iue_eval.modules import SCORERS
        from iue_eval.scoring import EvalContext, Runs
        engine = MockIUE(PipelineConfig(complexity_thresholds=(0.60, 0.95)),
                         lexicon=load_lexicon())
        runs = Runs(in_situ={i.id: engine.run(i) for i in ITEMS}, isolated={})
        report = SCORERS["complexity"](ITEMS, runs, EvalContext(engine=engine, resamples=20))
        self.assertGreater(report.get("under_routing_rate").value, 0.05)

    def test_an_injection_detector_that_ignores_stage_one_is_caught(self):
        result = run_suite(suite="fast", resamples=20,
                           config=PipelineConfig(read_stage1=False))
        failed = {(o.module, o.metric) for o in result.gates.failed}
        self.assertIn(("injection", "min_vector_tpr"), failed)


if __name__ == "__main__":
    unittest.main()
