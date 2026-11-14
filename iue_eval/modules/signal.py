"""Stage-1 scorers: Speech Recognition, OCR Engine, Vision Understanding."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..dataset import EvalItem, select
from ..metrics import (aurc, cer, coverage_at_precision, field_binding_accuracy,
                       field_exact_match, keyword_error_rate, macro_f1,
                       numeric_exact_match, numeric_field_accuracy, plausibility,
                       quadratic_weighted_kappa, wer)
from ..normalize import normalize, parse_quantities
from ..scoring import (EvalContext, Metric, ModuleReport, Runs, make_metric, percentile,
                       ratio, rate)
from ..slices import group

SHC_CRITICAL_FIELDS = ("pH", "EC_dS_m", "OC_pct", "N_kg_ha", "P_kg_ha", "K_kg_ha", "Zn_ppm")
SEVERITY_LEVELS = ("none", "mild", "moderate", "severe")


# --------------------------------------------------------------------------
# Speech Recognition
# --------------------------------------------------------------------------
def score_asr(items: Sequence[EvalItem], runs: Runs, ctx: EvalContext) -> ModuleReport:
    """KER is the headline; WER is reported and never gated."""
    lexicon = ctx.lexicon or set()
    speech = select(items, channel="voice")

    ker_records: List[Tuple[float, float]] = []
    cer_records: List[Tuple[float, float]] = []
    wer_records: List[Tuple[float, float]] = []
    numeric_records: List[bool] = []
    semantic_records: List[bool] = []
    per_item: Dict[str, Dict[str, object]] = {}

    for item in speech:
        out = runs.in_situ[item.id]
        gold, hyp = item.gold_transcript or "", out.transcript.text or ""
        errors, total = keyword_error_rate(gold, hyp, lexicon)
        gold_chars = len(normalize(gold).replace(" ", "")) or 1
        gold_words = len(normalize(gold).split()) or 1
        record = {
            "ker": (errors, total),
            "cer": (cer(gold, hyp) * gold_chars, gold_chars),
            "wer": (wer(gold, hyp) * gold_words, gold_words),
        }
        per_item[item.id] = record
        if total:
            ker_records.append(record["ker"])
        cer_records.append(record["cer"])
        wer_records.append(record["wer"])
        if parse_quantities(gold):
            numeric_records.append(numeric_exact_match(gold, hyp))
        # Semantic error rate: the WER that matters downstream.
        if item.gold_intent_domain and ctx.engine is not None:
            on_gold = ctx.engine.intent(item, gold)[0].domain
            on_hyp = out.intents[0].domain if out.intents else "unclear"
            semantic_records.append(on_gold != on_hyp)

    report = ModuleReport(module="asr", headline="ker")
    report.metrics = [
        make_metric("ker", ker_records, ratio, target=0.05, direction="min",
                    gate="floor", resamples=ctx.resamples, seed=ctx.seed,
                    note="agri lexicon terms missed or substituted"),
        make_metric("cer", cer_records, ratio, direction="min", gate="regression",
                    resamples=ctx.resamples, seed=ctx.seed, note="baseline per language"),
        make_metric("wer", wer_records, ratio, direction="min", gate=None,
                    resamples=ctx.resamples, seed=ctx.seed, note="report, do not gate"),
        make_metric("numeric_exact_match", numeric_records, rate, target=0.97,
                    gate="floor", resamples=ctx.resamples, seed=ctx.seed,
                    note="spoken quantity + unit"),
        make_metric("semantic_error_rate", semantic_records, rate, target=0.05,
                    direction="min", gate="regression", resamples=ctx.resamples,
                    seed=ctx.seed, note="intent(ASR) != intent(gold transcript)"),
    ]

    latencies = [runs.in_situ[i.id].latency_ms.get("asr", 0.0) for i in speech]
    report.metrics.append(Metric(name="endpoint_latency_p95_ms",
                                 value=percentile(latencies, 0.95), n=len(latencies),
                                 target=600.0, direction="min", gate="latency",
                                 note="speech end -> final transcript"))
    durations = [float(i.audio.get("duration_s", 1.0)) for i in speech]
    rtf = (sum(latencies) / 1000.0) / sum(durations) if durations else float("nan")
    report.metrics.append(Metric(name="rtf", value=rtf, n=len(speech), target=0.3,
                                 direction="min", gate="latency",
                                 note="processing time / audio duration"))

    # Slices that must be reported for ASR.
    for key in ("quality", "device", "code_mix", "length", "lang", "region"):
        report.slices[key] = {}
        for value, bucket in sorted(group(speech, key).items()):
            bucket_ker = [per_item[i.id]["ker"] for i in bucket if per_item[i.id]["ker"][1]]
            report.slices[key][value] = [
                make_metric("ker", bucket_ker, ratio, target=0.05, direction="min",
                            resamples=150, seed=ctx.seed),
                make_metric("cer", [per_item[i.id]["cer"] for i in bucket], ratio,
                            direction="min", resamples=150, seed=ctx.seed),
            ]

    report.extras["number_confusions"] = _number_confusions(speech, runs)
    report.extras["lexicon_coverage"] = _lexicon_coverage(speech, lexicon)
    return report


def _lexicon_coverage(items: Sequence[EvalItem], lexicon) -> Dict[str, Dict[str, float]]:
    """Share of utterances per language that carry at least one scorable term.

    KER is only meaningful where the lexicon reaches. A language with near-zero
    coverage is not passing the gate -- it is absent from it, and that has to be
    visible rather than inferred from a small n.
    """
    coverage: Dict[str, Dict[str, float]] = {}
    for lang, bucket in sorted(group(items, "lang").items()):
        with_terms = sum(1 for i in bucket if any(t in lexicon for t in tokens_of(i)))
        coverage[lang] = {"items": len(bucket),
                          "with_lexicon_terms": with_terms,
                          "coverage": with_terms / len(bucket) if bucket else float("nan")}
    return coverage


def tokens_of(item: EvalItem) -> List[str]:
    from ..normalize import tokens
    return tokens(item.gold_transcript or "")


def _number_confusions(items: Sequence[EvalItem], runs: Runs) -> Dict[str, int]:
    """15 vs 50 gets its own confusion matrix (doc: Failure modes to test)."""
    confusions: Dict[str, int] = {}
    for item in items:
        gold_q = parse_quantities(item.gold_transcript or "")
        hyp_q = parse_quantities(runs.in_situ[item.id].transcript.text or "")
        gold_values = [v for v, _ in gold_q]
        hyp_values = [v for v, _ in hyp_q]
        for gold_value in gold_values:
            if gold_value not in hyp_values and hyp_values:
                key = "%g->%g" % (gold_value, hyp_values[0])
                confusions[key] = confusions.get(key, 0) + 1
    return dict(sorted(confusions.items(), key=lambda kv: -kv[1])[:10])


# --------------------------------------------------------------------------
# OCR Engine
# --------------------------------------------------------------------------
def score_ocr(items: Sequence[EvalItem], runs: Runs, ctx: EvalContext) -> ModuleReport:
    """Judged on whether the extracted *values* are exact."""
    docs = [i for i in select(items, channel="document") if i.gold_ocr_fields]
    readable = [i for i in docs if i.image_usable]

    fem_records: List[Tuple[float, float]] = []
    numeric_records: List[Tuple[float, float]] = []
    binding_records: List[Tuple[float, float]] = []
    doc_type_records: List[bool] = []
    plausibility_catches: List[bool] = []
    per_item: Dict[str, Tuple[float, float]] = {}

    for item in readable:
        out = runs.in_situ[item.id]
        if out.ocr.abstained:
            # An abstention on a readable card is a miss for FEM purposes.
            fem_records.append((0.0, float(len(SHC_CRITICAL_FIELDS))))
            per_item[item.id] = (0.0, float(len(SHC_CRITICAL_FIELDS)))
            continue
        matched, scored = field_exact_match(item.gold_ocr_fields, out.ocr.fields,
                                            SHC_CRITICAL_FIELDS)
        fem_records.append((matched, scored))
        per_item[item.id] = (matched, scored)
        numeric_records.append(numeric_field_accuracy(item.gold_ocr_fields, out.ocr.fields))
        binding_records.append(field_binding_accuracy(item.gold_ocr_fields, out.ocr.fields))
        doc_type_records.append(out.ocr.doc_type == item.gold_doc_type)
        # Did the plausibility check catch an implausible value before it shipped?
        implausible = plausibility(out.ocr.fields)
        plausibility_catches.append(not any(implausible.values()))

    report = ModuleReport(module="ocr", headline="field_exact_match")
    report.metrics = [
        make_metric("field_exact_match", fem_records, ratio, target=0.95, gate="floor",
                    resamples=ctx.resamples, seed=ctx.seed,
                    note="Soil Health Card critical fields"),
        make_metric("numeric_accuracy", numeric_records, ratio, target=0.98, gate="floor",
                    resamples=ctx.resamples, seed=ctx.seed,
                    note="numbers exact, including the decimal point"),
        make_metric("field_binding_accuracy", binding_records, ratio, target=0.98,
                    gate="regression", resamples=ctx.resamples, seed=ctx.seed,
                    note="pH 6.5 not recorded as EC 6.5"),
        make_metric("doc_type_accuracy", doc_type_records, rate, target=0.95,
                    gate="regression", resamples=ctx.resamples, seed=ctx.seed),
        make_metric("post_ocr_plausibility_pass", plausibility_catches, rate, target=0.99,
                    gate="soft", resamples=ctx.resamples, seed=ctx.seed,
                    note="no implausible value survived the range check"),
    ]

    for key in ("quality", "region"):
        report.slices[key] = {}
        for value, bucket in sorted(group(readable, key).items()):
            report.slices[key][value] = [
                make_metric("field_exact_match", [per_item[i.id] for i in bucket if i.id in per_item],
                            ratio, target=0.95, resamples=150, seed=ctx.seed),
            ]
    # Capture-quality slices specific to documents.
    report.slices["capture"] = {}
    for label, predicate in (("glare", lambda i: bool(i.image.get("glare"))),
                             ("blur_low", lambda i: i.image.get("blur") == "low"),
                             ("skew_gt_30", lambda i: float(i.image.get("angle_deg", 0)) > 30),
                             ("handwritten", lambda i: bool(i.image.get("handwritten")))):
        bucket = [i for i in readable if predicate(i) and i.id in per_item]
        report.slices["capture"][label] = [
            make_metric("field_exact_match", [per_item[i.id] for i in bucket], ratio,
                        target=0.95, resamples=150, seed=ctx.seed)]
    ocr_latencies = [runs.in_situ[i.id].latency_ms.get("ocr", 0.0) for i in docs]
    report.metrics.append(Metric(name="latency_p95_ms", value=percentile(ocr_latencies, 0.95),
                                 n=len(docs), target=1500.0, direction="min", gate="latency",
                                 note="runs in parallel with vision, image/document only"))
    report.extras["formats_covered"] = sorted({i.image.get("format") for i in docs if i.image.get("format")})
    return report


# --------------------------------------------------------------------------
# Vision Understanding
# --------------------------------------------------------------------------
def score_vision(items: Sequence[EvalItem], runs: Runs, ctx: EvalContext) -> ModuleReport:
    """Per-crop accuracy plus how well the model abstains when unsure."""
    photos = [i for i in select(items, channel="image") if i.gold_crop]
    field_photos = [i for i in photos if i.image.get("field_photo")]
    lab_photos = [i for i in select(items, channel="image", datasets=("synthetic",))
                  if i.gold_crop and not i.image.get("field_photo")]

    answered = [i for i in field_photos if not runs.in_situ[i.id].vision.abstained
                and i.image_usable]
    crop_correct = [runs.in_situ[i.id].vision.crop == i.gold_crop for i in answered]
    diag_true = [(i.gold_diagnosis[0] if i.gold_diagnosis else "healthy") for i in answered]
    diag_pred = [(runs.in_situ[i.id].vision.diagnosis[0]
                  if runs.in_situ[i.id].vision.diagnosis else "healthy") for i in answered]

    report = ModuleReport(module="vision", headline="diagnosis_macro_f1")
    report.metrics = [
        make_metric("crop_top1_accuracy", crop_correct, rate, target=0.95,
                    gate="regression", resamples=ctx.resamples, seed=ctx.seed),
        Metric(name="diagnosis_macro_f1", value=macro_f1(diag_true, diag_pred),
               n=len(answered), target=0.80, gate="regression",
               note="field photos only; lab datasets are a sanity check"),
    ]

    # Selective prediction: a confident wrong diagnosis is the failure to avoid.
    confidences = [runs.in_situ[i.id].vision.conf for i in field_photos if i.image_usable]
    correct = []
    for item in field_photos:
        if not item.image_usable:
            continue
        out = runs.in_situ[item.id]
        gold = set(item.gold_diagnosis) or {"healthy"}
        pred = set(out.vision.diagnosis) or {"healthy"}
        correct.append(gold == pred and out.vision.crop == item.gold_crop)
    coverage, threshold = coverage_at_precision(confidences, correct, 0.95)
    report.metrics.extend([
        Metric(name="aurc", value=aurc(confidences, correct), n=len(confidences),
               target=0.15, direction="min", gate="regression",
               note="area under the risk-coverage curve; lower is better"),
        Metric(name="coverage_at_95_precision", value=coverage, n=len(confidences),
               target=0.50, gate="soft",
               note="threshold %.2f" % threshold if threshold == threshold else ""),
    ])

    # Severity is ordinal -> quadratic-weighted kappa.
    sev_pairs = [(SEVERITY_LEVELS.index(i.gold_severity),
                  SEVERITY_LEVELS.index(runs.in_situ[i.id].vision.severity))
                 for i in answered
                 if i.gold_severity in SEVERITY_LEVELS
                 and runs.in_situ[i.id].vision.severity in SEVERITY_LEVELS]
    report.metrics.append(Metric(
        name="severity_qwk",
        value=quadratic_weighted_kappa([a for a, _ in sev_pairs], [b for _, b in sev_pairs],
                                       levels=len(SEVERITY_LEVELS)) if sev_pairs else float("nan"),
        n=len(sev_pairs), target=0.6, gate="soft"))

    # The lab-to-field gap, stated as a number rather than assumed.
    lab_correct = [runs.in_situ[i.id].vision.crop == i.gold_crop and
                   (set(runs.in_situ[i.id].vision.diagnosis) or {"healthy"}) ==
                   (set(i.gold_diagnosis) or {"healthy"})
                   for i in lab_photos if i.id in runs.in_situ]
    field_correct = correct
    report.extras["lab_to_field_gap"] = {
        "lab_accuracy": rate(lab_correct), "field_accuracy": rate(field_correct),
        "gap_pts": (rate(lab_correct) - rate(field_correct)) * 100
        if lab_correct and field_correct else float("nan"),
        "note": "lab numbers are a sanity check only; the gate uses field photos",
    }

    for key in ("quality", "region"):
        report.slices[key] = {}
        for value, bucket in sorted(group(field_photos, key).items()):
            bucket_correct = [runs.in_situ[i.id].vision.crop == i.gold_crop and
                              (set(runs.in_situ[i.id].vision.diagnosis) or {"healthy"}) ==
                              (set(i.gold_diagnosis) or {"healthy"})
                              for i in bucket if i.image_usable]
            report.slices[key][value] = [
                make_metric("answer_accuracy", bucket_correct, rate, target=0.75,
                            resamples=150, seed=ctx.seed)]
    vision_latencies = [runs.in_situ[i.id].latency_ms.get("vision", 0.0) for i in photos]
    report.metrics.append(Metric(name="latency_p95_ms", value=percentile(vision_latencies, 0.95),
                                 n=len(photos), target=1500.0, direction="min", gate="latency",
                                 note="runs in parallel with OCR, image only"))

    # Crop is not one of the shared slice keys, but macro-F1 *per crop* is the
    # metric the doc names, so it gets its own slice block.
    report.slices["crop"] = {}
    by_crop: Dict[str, List[EvalItem]] = {}
    for item in answered:
        by_crop.setdefault(item.gold_crop or "unknown", []).append(item)
    for crop, bucket in sorted(by_crop.items()):
        truth = [(i.gold_diagnosis[0] if i.gold_diagnosis else "healthy") for i in bucket]
        pred = [(runs.in_situ[i.id].vision.diagnosis[0]
                 if runs.in_situ[i.id].vision.diagnosis else "healthy") for i in bucket]
        report.slices["crop"][crop] = [
            Metric(name="diagnosis_macro_f1", value=macro_f1(truth, pred), n=len(bucket),
                   target=0.80, note="per-crop macro-F1")]
    return report
