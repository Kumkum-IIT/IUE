"""Metric implementations grouped by what they score.

Only metrics this corpus can actually support are kept. Metrics whose test sets
or expert labels the demo does not have -- hallucination rate, out-of-scope
AUROC, multi-intent, inter-annotator kappa -- were removed rather than reported
from a sample too small to mean anything. See README, "Removed for lack of
resources".
"""
from .text import cer, wer, keyword_error_rate, numeric_exact_match
from .classification import (confusion_matrix, per_class_prf, macro_f1, expected_cost,
                             ece, set_f1, quadratic_weighted_kappa)
from .detection import (sweep_thresholds, recall_at_fpr, tpr_at_fpr, parity_gap,
                        over_refusal_rate)
from .selective import risk_coverage_curve, aurc, coverage_at_precision
from .routing import routing_rates, routing_efficiency, cost_quality_frontier
from .ocr import (field_exact_match, numeric_field_accuracy, field_binding_accuracy,
                  plausibility)

__all__ = [n for n in dir() if not n.startswith("_")]
