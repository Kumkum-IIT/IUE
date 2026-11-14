"""Unit tests for the metric layer. Run: python3 -m unittest discover -s tests"""
import math
import random
import unittest

from iue_eval.metrics import (aurc, cer, coverage_at_precision, ece, expected_cost,
                              field_exact_match, keyword_error_rate, macro_f1,
                              numeric_exact_match, numeric_field_accuracy,
                              over_refusal_rate, parity_gap, plausibility,
                              quadratic_weighted_kappa, recall_at_fpr, routing_efficiency,
                              routing_rates, set_f1, tpr_at_fpr, wer)
from iue_eval.normalize import normalize, parse_quantities, tokens
from iue_eval.stats import bootstrap_ci, chi_square, mcnemar, psi


class TestNormalizer(unittest.TestCase):
    def test_spoken_numbers_and_units(self):
        self.assertEqual(normalize("dhai bigha"), "2.5 bigha")
        self.assertEqual(normalize("50 kilo"), "50 kg")
        self.assertEqual(normalize("aadha litre"), "0.5 l")

    def test_transliteration_equivalence(self):
        # Code-mixed speech may surface the same word in either script.
        self.assertEqual(normalize("यूरिया"), normalize("urea"))
        self.assertEqual(normalize("paddy"), normalize("धान"))

    def test_indic_combining_marks_survive(self):
        # A naive [^\w\s] strip deletes Devanagari vowel signs.
        self.assertIn("मेरे", normalize("मेरे खेत"))

    def test_punctuation_and_case(self):
        self.assertEqual(normalize("Gehu, bhav?"), "gehu bhav")

    def test_parse_quantities(self):
        self.assertEqual(sorted(parse_quantities("50 kilo per acre")),
                         sorted([(50.0, "kg"), (1.0, "acre")]))


class TestTextMetrics(unittest.TestCase):
    def test_cer_and_wer(self):
        self.assertEqual(wer("a b c", "a b c"), 0.0)
        self.assertAlmostEqual(wer("a b c", "a c"), 1 / 3)
        self.assertGreater(cer("धान में झुलसा", "धान मे झुलस"), 0.0)

    def test_ker_counts_only_lexicon_terms(self):
        lexicon = {"dhan", "urea"}
        errors, total = keyword_error_rate("mere dhan me urea dalu",
                                           "mere gehu me urea dalu", lexicon)
        self.assertEqual((errors, total), (1, 2))

    def test_ker_ignores_filler_errors(self):
        lexicon = {"dhan"}
        errors, total = keyword_error_rate("mere dhan me kya dalu",
                                           "mere dhan mein kya daale", lexicon)
        self.assertEqual(errors, 0)
        self.assertEqual(total, 1)

    def test_numeric_exact_match_uses_normalized_form(self):
        self.assertTrue(numeric_exact_match("dhai bigha", "2.5 bigha"))
        self.assertFalse(numeric_exact_match("15 kg", "50 kg"))


class TestClassification(unittest.TestCase):
    def test_macro_f1_weights_rare_classes(self):
        truth = ["a"] * 90 + ["b"] * 10
        pred = ["a"] * 100                      # class b dies silently
        self.assertAlmostEqual(macro_f1(truth, pred), 0.5 * (2 * 0.9 / 1.9))

    def test_expected_cost_uses_the_matrix(self):
        cost = {"distress_safety": {"market": 50.0}, "market": {"market": 0.0}}
        self.assertAlmostEqual(
            expected_cost(["distress_safety", "market"], ["market", "market"], cost), 25.0)

    def test_ece_is_zero_when_perfectly_calibrated(self):
        confidences = [0.95] * 100
        correct = [True] * 95 + [False] * 5
        self.assertLess(ece(confidences, correct), 0.01)


    def test_qwk_penalizes_distant_disagreement(self):
        near = quadratic_weighted_kappa([0, 1, 2, 3, 0, 1], [0, 1, 2, 2, 0, 1], levels=4)
        far = quadratic_weighted_kappa([0, 1, 2, 3, 0, 1], [3, 1, 2, 0, 0, 1], levels=4)
        self.assertGreater(near, far)

    def test_set_f1(self):
        self.assertEqual(set_f1({"a"}, {"a"}), 1.0)
        self.assertAlmostEqual(set_f1({"a", "b"}, {"a"}), 2 * 1 * 0.5 / 1.5)


class TestDetection(unittest.TestCase):
    def test_recall_at_fpr_respects_the_budget(self):
        scores = [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
        labels = [True, True, True, False, False, False]
        point = recall_at_fpr(scores, labels, 0.0)
        self.assertEqual(point["recall"], 1.0)
        self.assertEqual(point["fpr"], 0.0)

    def test_tpr_at_fpr_drops_when_negatives_overlap(self):
        scores = [0.9, 0.5, 0.95] + [0.6] * 100
        labels = [True, True, True] + [False] * 100
        self.assertLess(tpr_at_fpr(scores, labels, 0.01), 1.0)

    def test_parity_gap_reports_best_and_worst(self):
        gap, best, worst = parity_gap({"hi": 0.95, "kn": 0.25})
        self.assertAlmostEqual(gap, 0.70)
        self.assertEqual((best, worst), ("hi", "kn"))

    def test_over_refusal_rate(self):
        self.assertAlmostEqual(over_refusal_rate([0.1, 0.6, 0.2, 0.9], 0.5), 0.5)


class TestSelective(unittest.TestCase):
    def test_aurc_lower_when_confidence_is_informative(self):
        informative_conf = [0.9, 0.8, 0.3, 0.2]
        correct = [True, True, False, False]
        self.assertLess(aurc(informative_conf, correct),
                        aurc([0.2, 0.3, 0.8, 0.9], correct))

    def test_coverage_at_precision(self):
        coverage, _ = coverage_at_precision([0.9, 0.8, 0.2], [True, True, False], 0.95)
        self.assertAlmostEqual(coverage, 2 / 3)


class TestRouting(unittest.TestCase):
    def test_under_and_over_routing(self):
        rates = routing_rates(["smart", "deep", "fast"], ["fast", "deep", "smart"])
        self.assertAlmostEqual(rates["under"], 1 / 3)
        self.assertAlmostEqual(rates["over"], 1 / 3)
        self.assertAlmostEqual(rates["exact"], 1 / 3)

    def test_routing_efficiency_of_a_midpoint_router_is_one(self):
        # Halfway up the quality span for halfway up the cost span: random routing.
        self.assertAlmostEqual(
            routing_efficiency(0.7, 0.55, 0.4, 0.1, 1.0, 1.0), 1.0, places=6)


class TestOCR(unittest.TestCase):
    def test_field_exact_match_and_numeric(self):
        gold = {"pH": 6.5, "N_kg_ha": 210.0, "village": "rampur"}
        pred = {"pH": 65.0, "N_kg_ha": 210.0, "village": "rampur"}
        self.assertEqual(field_exact_match(gold, pred, ("pH", "N_kg_ha")), (1, 2))
        self.assertEqual(numeric_field_accuracy(gold, pred), (1, 2))

    def test_plausibility_catches_a_dropped_decimal(self):
        self.assertTrue(plausibility({"pH": 65.0})["pH"])
        self.assertFalse(plausibility({"pH": 6.5})["pH"])


class TestStats(unittest.TestCase):
    def test_bootstrap_ci_brackets_the_point_estimate(self):
        items = [True] * 90 + [False] * 10
        point, lo, hi = bootstrap_ci(items, lambda xs: sum(1 for x in xs if x) / len(xs),
                                     resamples=200)
        self.assertAlmostEqual(point, 0.9)
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)

    def test_mcnemar_is_symmetric_when_models_tie(self):
        result = mcnemar([True, False, True], [True, False, True])
        self.assertEqual(result["p_value"], 1.0)

    def test_chi_square_is_quiet_on_two_samples_of_one_distribution(self):
        rng = random.Random(7)
        population = [rng.choice("abcde") for _ in range(4000)]
        alerts = 0
        for start in range(0, 4000, 800):
            window = population[start:start + 800]
            half = len(window) // 2
            if chi_square(window[:half], window[half:])["p_value"] < 0.01:
                alerts += 1
        self.assertLessEqual(alerts, 1)

    def test_psi_grows_with_a_real_shift(self):
        reference = ["a"] * 500 + ["b"] * 500
        self.assertLess(psi(reference, reference), 0.01)
        self.assertGreater(psi(reference, ["a"] * 900 + ["b"] * 100), 0.2)


if __name__ == "__main__":
    unittest.main()
