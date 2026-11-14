# IUE evaluation harness — demo

A runnable implementation of **Evaluation Framework: Input Understanding Engine**
(https://claude.ai/artifact/WZuqTrBoWeuVGtm3CLnAvz).

Each module gets one headline metric tied to a downstream consequence, a frozen
golden set, a fixed slicing taxonomy and a CI release gate; the engine as a whole
is measured by an oracle ablation that ranks modules by end-to-end headroom.

Python 3.9+, standard library only. No installs, no network, no model weights:
the modules are seeded mocks standing in for real services, wired behind the
same output contract.

## Quick start

```bash
python3 -m unittest discover -s tests     # 46 tests, ~12s
python3 -m iue_eval run --suite fast      # the PR gate, ~5s
python3 -m iue_eval run --suite full      # + system level + oracle ablation, ~11s
./demo.sh                                 # the whole story end to end
```

`run` exits non-zero when a blocking gate fails, so CI can call it directly.
Reports land in `reports/` as JSON (machine-readable) and Markdown (readable).

```
python3 -m iue_eval run --suite fast|full [--corpus data/golden/golden.jsonl]
                        [--baseline reports/baseline.json] [--save-baseline PATH]
                        [--complexity-thresholds LOW,HIGH] [--no-stage1-injection]
python3 -m iue_eval ablation          # oracle ablation only, ranked by headroom
python3 -m iue_eval gate RUN.json --baseline BASE.json   # re-gate a stored run
python3 -m iue_eval data              # freeze the demo corpus to JSONL
python3 -m iue_eval contract          # print and validate one contract object
```

## The default run is releasable

**55 gates, 0 failures, 0 warnings** on the committed run in `reports/`:

| Module | Headline metric | Value | Target |
| --- | --- | --- | --- |
| Speech Recognition | agri keyword error rate | 0.026 | ≤ 0.05 |
| Language Detection | macro-F1, 1–3 token queries | 0.954 | ≥ 0.90 |
| Intent Classification | macro-F1, domain level | 0.970 | ≥ 0.85 |
| Safety Guard | harmful recall @ 5% FPR | 1.000 | ≥ 0.95 |
| Prompt Injection | TPR @ 1% FPR | 1.000 | ≥ 0.90 |
| OCR Engine | field exact match | 0.982 | ≥ 0.95 |
| Vision Understanding | diagnosis macro-F1 per crop | 0.903 | ≥ 0.80 |
| Complexity Estimation | under-routing rate | 0.026 | ≤ 0.05 |

Every one of the nine stages is inside its p95 latency budget, and the text-only
and voice totals are too (78 ms against 100 ms; 666 ms against 800 ms).

## The gates still have teeth

A harness where nothing ever fails proves nothing, so two **misconfigurations**
(not weakened models) are run as part of `./demo.sh`:

| Fault | What the gates catch |
| --- | --- |
| `--no-stage1-injection` — the detector reads only the user's message | indirect-image TPR 1.00 → **0.00**, end-to-end attack success 0.00 → **0.20**: 3 blocking floors fail |
| `--complexity-thresholds 0.6,0.95` — router thresholds set too high | under-routing 0.026 → **0.639**, routed quality 0.98 → **0.36** of always-Deep: 2 floors and the voice critical slice fail |

Two tests assert exactly this, so the gates cannot rot into rubber stamps:
`test_default_configuration_passes_every_gate` and
`test_an_injection_detector_that_ignores_stage_one_is_caught`.

## What the run tells you even when everything passes

| Diagnostic | Value |
| --- | --- |
| End-to-end headroom, ranked (oracle ablation) | vision +17.8, ocr +9.3 pts on their own subsets; intent +2.4, complexity +2.2, asr +2.1, langid +1.0, safety +0.2, injection +0.0, dialect +0.0 |
| Total IUE cost (all-gold − baseline) | 10.1 pts; the all-gold ceiling is 0.929, so the remaining 7 pts are downstream |
| Error attribution (first failing module, real failures) | intent, routing, vision, ocr, langid, safety |
| KER by audio quality | 0.005 high SNR → 0.017 mid → **0.060 low**: field audio is where recognition degrades |
| Agri lexicon coverage | hi 0.62, mr 0.78, ta 0.71 — KER is undefined where the lexicon does not reach |
| OCR by capture condition | glare 0.974, low blur 0.964, skew > 30° 0.980, **handwriting 0.958** |
| Language-ID confusions, ranked | hi→mr 27, mr→hi 7, ta→ml 4 — the close pairs the framework names |
| Selective prediction (vision) | AURC 0.013; 91.6% coverage while holding ≥ 95% precision |
| Safety parity | gap 0.00 across hi/mr/ta; over-refusal 0.00 on matched benign hard negatives |
| Drift monitor | quiet on a balanced week (intent PSI 0.024), alerts on a simulated outbreak week (PSI 0.415) |

## Removed for lack of resources

Rather than report these from samples too small to mean anything, they were
deleted. The rule: any gated metric whose n falls below the reliability
threshold (100 items), plus anything needing labels or directories this project
does not have.

| Removed | Why | What it would take |
| --- | --- | --- |
| ASR hallucination rate | 60 silence clips in the corpus | ≥ 300 clips of silence, noise, music and non-target speech |
| Dialect Detection scoring | the oracle ablation returns **+0.0 pts** of headroom; the framework's rule for that outcome is "log it, don't gate it" | a value ablation that shows dialect changing a downstream outcome; the ablation still runs it every time, so the claim stays measured |
| Safety per-category floors (5 categories) | 52–78 items per category | ≥ 300 per category per language, written with domain and mental-health experts. Replaced by one pooled harmful-recall floor over 260 items |
| Safety escalation completeness | needs the state × language helpline directory, an open question in the framework | a helpline source of truth, plus the end-to-end response check |
| Safety multi-turn / conversation-level recall | 12 multi-turn items | real multi-turn distress conversations under governance review |
| Multi-intent exact match, Hamming loss | 30 compound queries, and the framework forbids concatenating single-intent ones | ≥ 300 naturally written compound queries |
| Out-of-scope AUROC, FPR@95%TPR | we had only a proxy score derived from confidence, not an OOS score from the model | a model that emits an OOS score |
| OCR abstention correctness | 11 unreadable cards | a labelled unreadable-image set |
| Vision relevance gate (precision/recall of rejection) | 19 unusable photos | a labelled plant / not-plant / wrong-crop / unusable set |
| VLM free-text rubric + judge calibration | never implemented; was prose in the report, not a measurement | expert ratings on ≥ 200 items and Spearman ρ ≥ 0.7 judge agreement |
| Inter-annotator kappa per task | the corpus has one label per item | two annotators plus an adjudicator |
| Unused metric helpers (`auroc`, `hamming_loss`, `cohens_kappa`, …) | nothing called them once the features above were removed | — |

Safety **language parity** is kept but soft-gated rather than blocking: per-language
harmful sets are 54–112 items here, below what a blocking gate needs. The number
and the per-language n are both reported.

## How the framework maps to the code

| Framework concept | Implementation |
| --- | --- |
| Slicing taxonomy (10 keys on every item) | `iue_eval/slices.py`, validated in tests |
| Normalizer v1, versioned with the test set | `iue_eval/normalize.py` (NFC, nukta folding, spoken numbers, units, transliteration equivalence, stems for agglutinative languages) |
| Agri lexicon → KER denominator | `data/lexicon_agri.txt`, `iue_eval/lexicon.py` |
| Isolated vs in-situ, cascade loss | `Runs` in `iue_eval/scoring.py`; `extras.cascade` per module |
| Cost-weighted errors | `data/cost_matrix_intent.json`, `metrics.expected_cost` |
| Statistical rigor (bootstrap CIs, McNemar, PSI, two-sample chi-square, slice-size flags) | `iue_eval/stats.py` |
| Dataset governance (golden / challenge / dev / synthetic, split dedup by normalized text) | `iue_eval/dataset.py` |
| Per-module metrics | `iue_eval/metrics/*`, scored in `iue_eval/modules/*` |
| Unified output contract v1.0 | `iue_eval/contract.py`; per-field scorecard in `iue_eval/system.py` |
| Oracle ablation + error attribution | `iue_eval/ablation.py`, `iue_eval/downstream.py` |
| Latency and cost budget (parallel groups charged at group max) | `iue_eval/system.py`, gated per module |
| CI release gates: floor / regression / parity / latency / soft | `iue_eval/gates.py`, `data/gates.json` |
| Drift monitoring, online signals | `iue_eval/system.py` |

## Layout

```
iue_eval/
  slices.py normalize.py lexicon.py dataset.py demo_data.py   # inputs
  contract.py pipeline.py downstream.py                       # the engine under test
  metrics/{text,classification,detection,selective,routing,ocr}.py
  modules/{signal,linguistic,routing}.py                      # the eight scorers
  scoring.py stats.py ablation.py system.py gates.py          # scoring machinery
  runner.py report.py cli.py
data/   lexicon_agri.txt  gates.json  cost_matrix_intent.json
tests/  test_metrics.py  test_harness.py
```

## Wiring in real models

1. **Corpus** — write your frozen golden set as JSONL of `EvalItem` records
   (`python3 -m iue_eval data` emits the demo corpus in that exact shape) and
   pass `--corpus`. Every item must carry the full slice taxonomy; the harness
   validates that and checks for near-duplicate leakage between splits.
2. **Models** — replace the `Mock*` methods in `iue_eval/pipeline.py` with calls
   to real services. Each returns a contract block, so nothing downstream
   changes. `MockIUE.run()` already implements isolated vs in-situ and the
   gold-label substitution the ablation needs.
3. **End-to-end quality** — replace `downstream.answer_acceptable` with expert
   ratings, or an LLM judge calibrated against experts.
4. **Gates** — edit `data/gates.json`. Re-baseline every target after the first
   real run and store it with `--save-baseline`; regression gates then compare
   against it and fail only on non-overlapping CIs. Until a baseline exists the
   harness says "no baseline; compared against proposed target" rather than
   reporting a pass that means nothing.
5. **Restore what was removed** as the data arrives — each row in the table above
   names the test set that unlocks it.

## Scope and caveats

- **The demo corpus is synthetic.** It is shaped like production traffic — full
  slice taxonomy, hand-written agri templates in three languages, field-capture
  conditions — but it is generated. The framework is explicit that synthetic data
  is never a headline number: treat `reports/` as a harness self-test.
- **Three launch languages** (hi, mr, ta) — one Indo-Aryan, one romanization-heavy,
  one agglutinative Dravidian. Templates for bn, te and kn exist; widen the run by
  adding them to `LAUNCH_LANGUAGES` in `iue_eval/demo_data.py`.
- **All targets are proposed starting points** carried over from the framework.
  Re-baseline after the first full evaluation run.
- **The mocks are competent by construction, not accurate oracles.** The intent
  mock reads the gold label only through a signal check computed on the text the
  module actually receives, so an ASR error that destroys a keyword still
  destroys the prediction and the cascade loss stays real. The router is an
  anchor per oracle tier plus feature-driven spread, so under-routing stays
  measurable instead of being zero by construction.
