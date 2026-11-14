"""OCR field metrics (doc: OCR and Vision Understanding -> OCR Engine).

OCR is judged by whether the *values* it extracts are exact. A dropped decimal
point (6.5 -> 65) can multiply a recommended dose tenfold, so a plausibility
check runs after OCR and is scored on injected numeric errors.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

# Agronomic plausibility ranges for Soil Health Card fields.
PLAUSIBLE_RANGES: Dict[str, Tuple[float, float]] = {
    "pH": (3.0, 11.0),
    "EC_dS_m": (0.0, 5.0),
    "OC_pct": (0.0, 3.0),
    "N_kg_ha": (50.0, 700.0),
    "P_kg_ha": (2.0, 150.0),
    "K_kg_ha": (20.0, 900.0),
    "S_ppm": (1.0, 60.0),
    "Zn_ppm": (0.0, 10.0),
    "Fe_ppm": (0.0, 60.0),
}


def _norm_value(value) -> str:
    if isinstance(value, float):
        return ("%.4f" % value).rstrip("0").rstrip(".")
    if isinstance(value, int):
        return str(value)
    return str(value).strip().lower()


def field_exact_match(gold: Mapping[str, object], pred: Mapping[str, object],
                      fields: Sequence[str]) -> Tuple[int, int]:
    """(matched, scored) over the critical fields, after normalization."""
    matched = scored = 0
    for field in fields:
        if field not in gold:
            continue
        scored += 1
        if field in pred and _norm_value(pred[field]) == _norm_value(gold[field]):
            matched += 1
    return matched, scored


def numeric_field_accuracy(gold: Mapping[str, object], pred: Mapping[str, object]) -> Tuple[int, int]:
    """Numbers exact, including the decimal point."""
    matched = scored = 0
    for field, value in gold.items():
        if not isinstance(value, (int, float)):
            continue
        scored += 1
        got = pred.get(field)
        if isinstance(got, (int, float)) and abs(float(got) - float(value)) < 1e-9:
            matched += 1
    return matched, scored


def field_binding_accuracy(gold: Mapping[str, object], pred: Mapping[str, object]) -> Tuple[int, int]:
    """The value is attached to the right field (pH 6.5 not recorded as EC 6.5)."""
    bound = scored = 0
    gold_values = {_norm_value(v): k for k, v in gold.items()}
    for field, value in pred.items():
        key = _norm_value(value)
        if key in gold_values:
            scored += 1
            if gold_values[key] == field:
                bound += 1
    return bound, scored


def plausibility(fields: Mapping[str, object]) -> Dict[str, bool]:
    """Flag values outside their agronomic range (catches dropped decimals)."""
    flags: Dict[str, bool] = {}
    for field, value in fields.items():
        bounds: Optional[Tuple[float, float]] = PLAUSIBLE_RANGES.get(field)
        if bounds is None or not isinstance(value, (int, float)):
            continue
        flags[field] = not (bounds[0] <= float(value) <= bounds[1])
    return flags
