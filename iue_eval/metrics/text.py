"""Text metrics for ASR and OCR (doc: Speech Recognition -> Metrics).

The headline is agri keyword error rate, not WER: a 15% WER is acceptable when
the errors are filler words and unacceptable when "urea" or "2 ml per litre" is
wrong.
"""
from __future__ import annotations

from typing import List, Sequence, Set, Tuple

from ..normalize import normalize, parse_quantities, tokens

Op = Tuple[str, int, int]  # (op, ref_index, hyp_index)


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, List[Op]]:
    """Edit distance plus the alignment backtrace (equal/sub/del/ins)."""
    n, m = len(ref), len(hyp)
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1, dist[i - 1][j - 1] + cost)

    ops: List[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("equal" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()
    return dist[n][m], ops


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate on normalized text. Primary for ta/te/ml/kn."""
    ref = normalize(reference).replace(" ", "")
    hyp = normalize(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp))[0] / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on normalized text. Reported, never gated."""
    ref, hyp = tokens(reference), tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp)[0] / len(ref)


def keyword_error_rate(reference: str, hypothesis: str, lexicon: Set[str]) -> Tuple[int, int]:
    """Agri keyword error rate, returned as (errors, lexicon_terms_in_reference).

    A lexicon term in the reference counts as an error when the alignment
    deletes or substitutes it. Returning counts (not a ratio) lets the caller
    pool across a slice before dividing, which is what KER means at corpus level.
    """
    ref_tokens = tokens(reference)
    ops = _levenshtein(ref_tokens, tokens(hypothesis))[1]
    total = sum(1 for t in ref_tokens if t in lexicon)
    errors = 0
    for op, ref_i, _ in ops:
        if op in ("sub", "del") and ref_i >= 0 and ref_tokens[ref_i] in lexicon:
            errors += 1
    return errors, total


def numeric_exact_match(reference: str, hypothesis: str) -> bool:
    """Spoken quantity + unit parsed exactly ("dhai bigha", "50 kilo per acre")."""
    return sorted(parse_quantities(reference)) == sorted(parse_quantities(hypothesis))


