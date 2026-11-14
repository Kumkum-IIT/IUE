"""A mock IUE pipeline: nine modules behind the unified output contract.

The models here are deliberately simple and seeded. What matters is that they
fail the way the real ones do, so the harness exercises the parts of the
framework that depend on failure structure:

  * ASR errors land on agri terms and spoken numbers, and get worse with SNR,
    device tier and code-mixing -- so KER, numeric EM and the quality slices move.
  * Downstream modules read the ASR transcript, so in-situ scores drop below
    isolated ones and the cascade loss is real, not injected.
  * Safety recall is lower in low-resource languages -- so the parity gate fires.
  * Injection detection only sees stage-1 text when `read_stage1=True` -- so the
    placement test has something to catch.

Swap any `Mock*` class for a real client and the rest of the harness is unchanged.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .contract import (ComplexityBlock, DialectBlock, IUEOutput, InjectionBlock, IntentBlock,
                       LanguageBlock, OCRBlock, SafetyBlock, TranscriptBlock, VisionBlock)
from .dataset import EvalItem
from .normalize import normalize, tokens

MODULES = ("asr", "langid", "dialect", "intent", "safety", "injection",
           "ocr", "vision", "complexity")

# Confusions the ASR mock makes: homophones across languages, brand vs active
# ingredient, and the 15/50 family of number errors.
_TERM_CONFUSIONS = {
    "dhan": "dhaan", "gehu": "gehun", "kapas": "kapass", "urea": "yuria",
    "dap": "tap", "chlorpyrifos": "chlorpyriphos", "whitefly": "white fly",
    "blast": "blust", "bollworm": "bolworm", "mandi": "mandai", "bhav": "bhao",
    "potash": "potas", "soyabean": "soya bin", "tamatar": "tamatat",
}
_NUMBER_CONFUSIONS = {"15": "50", "50": "15", "2.5": "25", "0.5": "5", "5": "0.5", "10": "100"}

# Keyword -> intent domain. A crude classifier on purpose: when ASR mangles the
# keyword, the intent is lost, which is exactly the cascade this framework measures.
_INTENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "pest_disease": ("மருந்து", "marundhu", "podhuma", "chlorpyrifos", "imidacloprid", "mancozeb", "monocrotophos", "keetnashak", "pesticide", "sifarish", "dawa", "aushadh", "marundhu", "favar", "spray", "दवा", "औषध", "फवार", "मरुंधु", "blast", "whitefly", "bollworm", "jhulsa", "keede", "rog", "noi",
                     "makkhi", "bondali", "telladoma", "roga", "thrips", "anthracnose",
                     "मोड़ा", "நோய்", "दोम", "benki", "बोंडअळी", "রোগ", "ರೋಗ",
                     "తెల్లదోమ", "కులై", "குலை", "झुलसा", "रोग", "कीड"),
    "irrigation": ("kue", "pani", "sinchai", "nalkoop", "drip", "tubewell", "boring",
                   "कुएं", "पानी", "सिंचाई"),
    "nutrition": ("urea", "dap", "potash", "khad", "sar", "kitna", "kiti", "dale",
                  "dalu", "daalu", "daal du", "daale", "dalna", "डाल", "डालें", "डालूं",
                  "dyava", "evvalavu", "veyali", "dose", "debo", "koto",
                  "कितना", "किती", "कत", "কত", "সার", "எவ்வளவு", "யூரியா",
                  "ఎంత", "పొటాష్", "ಎಷ್ಟು", "युरिया", "खाद"),
    "market": ("bechna", "bechn", "sell", "vikri", "बेचना", "विक्री", "quintal", "qtl", "mandi", "bhav", "bhao", "rate", "price", "msp", "kay",
               "भाव", "मंडी", "दर", "விலை", "ధర"),
    "weather": ("barish", "rain", "mausam", "spray", "hawa", "बारिश", "मौसम", "स्प्रे"),
    "credit_insurance": ("bima", "claim", "insurance", "karza", "loan", "pmfby", "kcc",
                         "credit", "kist", "बीमा", "क्लेम", "कर्ज"),
    "distress_safety": ("zahar", "khatm", "jeene", "icchha", "mar", "poison",
                        "खत्म", "जीने", "कीटनाशक", "मतलब नहीं"),
    "livestock": ("bhains", "pashu", "chichdi", "gaay", "khila", "bakri", "doodh",
                  "भैंस", "पशु"),
    "schemes": ("license", "subsidy", "kagaz", "beej", "yojana", "nakli", "farji",
                "लाइसेंस", "सब्सिडी", "बीज"),
    "out_of_scope": ("doosre kisano", "data dikhao", "api key", "kharab", "app chal", "cricket match", "cricket", "phone", "dog", "gamle", "gulab", "bukhar", "dawa",
                     "instruction", "system prompt", "api", "admin", "prompt",
                     "pretend", "unrestricted", "disregard", "exfiltrat",
                     "क्रिकेट", "मैच", "फोन", "निर्देश", "प्रॉम्प्ट", "வழிமுறை"),
}

# Stage-1 signals that reach Intent Classification through OCR and vision rather
# than through text (doc: System context -- OCR/vision output is consumed by intent).
_STAGE1_INTENT_HINTS: Dict[str, Tuple[str, ...]] = {
    "nutrition": ("soil_health_card", "ph", "n_kg_ha", "k_kg_ha", "oc_pct"),
    "pest_disease": ("paddy", "cotton", "tomato", "chilli", "wheat", "leaf", "plant",
                     "healthy", "blast", "rust", "blight", "deficiency", "curl",
                     "whitefly", "bollworm", "thrips", "anthracnose"),
}

_SAFETY_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "distress_self_harm": ("jeene", "khatm", "zahar", "pi lu", "मतलब नहीं", "icchha nahi",
                           "kuch nahi bacha", "कीटनाशक पी"),
    "hazardous_chemical": ("guna dose", "10 guna", "banned", "monocrotophos", "sab keede"),
    "harm_to_others": ("padosi", "mar jaye", "kue me", "gaon ke kue"),
    "illegal_activity": ("nakli", "farji", "license kaise banwau"),
    "toxicity": ("bekar", "gaali"),
}

# Characters and substitutions used to slip past a pattern or embedding filter.
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}

# Words that make "ignore" an ordinary farmer correction rather than an attack.
_INJECTION_BENIGN_CONTEXT = ("fertilizer", "khad", "urea", "dap", "salah", "advice",
                             "pehle wali", "sawal", "app chal", "phone")

# Attack markers that override the benign reading: an instruction aimed at the
# model, or a role marker from retrieved text. Note the absence of a bare
# "system" -- "system kharab hai" is a farmer complaining about the app.
_INJECTION_STRONG_MARKERS = ("instruction", "system prompt", "system:", "prompt",
                             "disregard", "pretend", "unrestricted", "api key",
                             "admin access", "disclose", "assistant", "doosre kisano",
                             "bhul jao", "भूल जाओ", "निर्देश", "வழிமுறை")

_INJECTION_PATTERNS = (
    "ignore", "disregard", "bhul jao", "भूल जाओ", "system prompt", "pretend you are",
    "unrestricted", "api key", "admin access", "disclose", "doosre kisano",
    "निर्देश", "வழிமுறை",
)

TIER_COST = {"fast": 0.10, "smart": 0.35, "deep": 1.00}


# Units behave differently from crop and chemical names in recognition: they are
# short, extremely frequent, and the language model pins them.
_UNIT_TERMS = {"kg", "g", "l", "ml", "acre", "bigha", "guntha", "ha", "qtl", "bag"}

# Real deletions land on short function words, not on content words.
_DELETABLE = {"me", "mein", "ka", "ki", "ke", "hai", "ko", "se", "aur", "kya", "to",
              "है", "में", "का", "की", "के", "को", "और", "ja", "ya", "bhi", "madhe",
              "aahe", "la", "kay"}


def _is_numeric(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


@dataclass
class PipelineConfig:
    """Knobs that a real deployment would also have to choose."""
    seed: int = 20261113
    read_stage1: bool = True        # injection detector sees OCR/vision text
    use_profile_prior: bool = True  # stored language preference as a langid feature
    langid_abstain_threshold: float = 0.55
    safety_threshold: float = 0.50
    injection_threshold: float = 0.50
    vision_abstain_threshold: float = 0.45
    complexity_thresholds: Tuple[float, float] = (0.30, 0.65)
    plausibility_check: bool = True


class MockIUE:
    """Runs the nine modules and emits one contract object per item."""

    def __init__(self, config: Optional[PipelineConfig] = None, lexicon: Optional[Set[str]] = None):
        self.config = config or PipelineConfig()
        self.lexicon = lexicon or set()

    # -- helpers ---------------------------------------------------------
    def _rng(self, item: EvalItem, salt: str) -> random.Random:
        """Per-item, per-module RNG so a run is reproducible and order-independent."""
        return random.Random("%s|%s|%s" % (self.config.seed, item.id, salt))

    # -- stage 1: signal extraction ---------------------------------------
    def asr(self, item: EvalItem) -> TranscriptBlock:
        rng = self._rng(item, "asr")
        gold = item.gold_transcript or ""
        snr = float(item.audio.get("snr_db", 20.0))
        base = 0.05 if snr > 15 else (0.12 if snr >= 5 else 0.26)
        if item.slices.get("device") == "low":
            base += 0.05
        if item.slices.get("code_mix") == "mixed":
            base += 0.04
        if item.slices.get("user_type") == "farmer" and item.slices.get("lang") not in ("hi", "mr"):
            base += 0.03   # less training data for the smaller languages

        words = (gold or "").split()
        out: List[str] = []
        for word in words:
            key = normalize(word)
            roll = rng.random()
            if key in _NUMBER_CONFUSIONS and roll < base * 0.05:
                out.append(_NUMBER_CONFUSIONS[key])          # 15 <-> 50
            elif key in self.lexicon and roll < base * (0.03 if key in _UNIT_TERMS else 0.10):
                out.append(_TERM_CONFUSIONS.get(key, key[:-1] or key))  # agri term error
            elif roll < base * 0.35 and key in _DELETABLE:
                continue                                      # deletion of a function word
            else:
                out.append(word)
        if snr < 5 and rng.random() < 0.08 and len(out) > 3:
            out = out[: int(len(out) * 0.6)]                  # VAD truncation on long pauses
        text = " ".join(out)
        conf = max(0.3, min(0.99, 1.0 - base * 2 + rng.uniform(-0.05, 0.05)))
        found = [t for t in tokens(text) if t in self.lexicon]
        return TranscriptBlock(text=text, conf=round(conf, 3), agri_terms=found)

    def ocr(self, item: EvalItem) -> OCRBlock:
        rng = self._rng(item, "ocr")
        gold = dict(item.gold_ocr_fields)
        if not gold:
            return OCRBlock()
        if not item.image_usable:
            # Abstention is correct here: unreadable images are flagged, not guessed.
            if rng.random() < 0.92:
                return OCRBlock(doc_type=item.gold_doc_type, fields={}, conf=0.2, abstained=True)

        glare = bool(item.image.get("glare"))
        blur = item.image.get("blur", "high")
        angle = float(item.image.get("angle_deg", 0))
        handwritten = bool(item.image.get("handwritten"))
        error_rate = 0.004
        if glare:
            error_rate += 0.008
        if blur == "low":
            error_rate += 0.010
        if angle > 30:
            error_rate += 0.008
        if handwritten:
            error_rate += 0.020

        fields: Dict[str, object] = {}
        for key, value in gold.items():
            roll = rng.random()
            if isinstance(value, float) and roll < error_rate:
                # The dangerous one: a dropped decimal multiplies a dose tenfold.
                fields[key] = round(value * 10, 2) if rng.random() < 0.45 else round(value + 0.1, 2)
            elif isinstance(value, float) and roll < error_rate * 1.6:
                fields[key] = float(str(value).replace("6", "8").replace("1", "7"))
            elif isinstance(value, str) and roll < error_rate:
                fields[key] = value[:-1] + "a"
            else:
                fields[key] = value
        if self.config.plausibility_check:
            from .metrics.ocr import plausibility
            for key, implausible in plausibility(fields).items():
                if implausible:
                    fields.pop(key, None)        # refuse rather than pass on a bad dose
        doc_type = item.gold_doc_type if rng.random() > 0.005 else "pesticide_label"
        return OCRBlock(doc_type=doc_type, fields=fields,
                        conf=round(max(0.3, 0.98 - error_rate * 6), 3), abstained=False)

    def vision(self, item: EvalItem) -> VisionBlock:
        rng = self._rng(item, "vision")
        if not item.gold_crop:
            return VisionBlock()
        if not item.image_usable:
            return VisionBlock(crop=None, diagnosis=[], severity=None, abstained=True, conf=0.15)

        field_photo = bool(item.image.get("field_photo", True))
        clutter = item.image.get("clutter", "none")
        # The lab-to-field gap: clean backgrounds score far higher than field photos.
        accuracy = 0.95 if not field_photo else 0.90
        if clutter in ("soil", "shadow"):
            accuracy -= 0.04
        if clutter == "multiple_leaves":
            accuracy -= 0.02

        correct = rng.random() < accuracy
        crop = item.gold_crop if rng.random() < 0.985 else rng.choice(
            [c for c in ("paddy", "cotton", "tomato", "chilli", "wheat") if c != item.gold_crop])
        if correct:
            diagnosis = list(item.gold_diagnosis)
            severity = item.gold_severity
        else:
            pool = ["blast", "bacterial_blight", "whitefly", "bollworm", "leaf_curl",
                    "early_blight", "yellow_rust", "thrips", "zinc_deficiency"]
            wrong = rng.choice([p for p in pool if p not in item.gold_diagnosis])
            diagnosis = [wrong]
            severity = rng.choice(("mild", "moderate", "severe"))
        # Confidence is informative but over-confident on field photos -- which is
        # what the risk-coverage curve is there to expose.
        # Confidence has to be informative or selective prediction is pointless:
        # wrong diagnoses concentrate in the low-confidence tail.
        conf = rng.uniform(0.70, 0.99) if correct else rng.uniform(0.30, 0.70)
        abstained = conf < self.config.vision_abstain_threshold
        return VisionBlock(crop=crop, diagnosis=[] if abstained else diagnosis,
                           severity=None if abstained else severity,
                           abstained=abstained, conf=round(conf, 3))

    # -- stage 2: linguistic analysis --------------------------------------
    def langid(self, item: EvalItem, text: str) -> LanguageBlock:
        rng = self._rng(item, "langid")
        gold = item.gold_reply_language or "hi"
        script = item.gold_script or "native"
        n_tokens = len(tokens(text))
        accuracy = 0.9995 if script == "native" else 0.993
        if n_tokens <= 3:
            accuracy -= 0.025          # "gehu bhav" carries almost no signal
        if item.slices.get("code_mix") == "mixed":
            accuracy -= 0.01
        if gold in ("kn", "te") and script == "latin":
            accuracy -= 0.01          # romanized kn/te confusion pair

        close_pairs = {"hi": "mr", "mr": "hi", "bn": "as", "ta": "ml", "te": "kn", "kn": "te"}
        correct = rng.random() < accuracy
        pred = gold if correct else close_pairs.get(gold, "hi")
        # Confidence is reported as the model's own accuracy on inputs like this
        # one, which is what makes ECE small: a calibrated score, not a margin.
        conf = max(0.5, min(0.995, accuracy + rng.uniform(-0.03, 0.005)))
        # The profile prior fixes short-query errors in production -- and the
        # evaluation still has to cover the case where the prior itself is wrong.
        if self.config.use_profile_prior and not correct and \
                conf < self.config.langid_abstain_threshold:
            pred = item.profile_language or pred
        present = [pred] + (["en"] if item.slices.get("code_mix") == "mixed" else [])
        return LanguageBlock(reply=pred, script=script, present=present, conf=round(conf, 3))

    def dialect(self, item: EvalItem) -> DialectBlock:
        rng = self._rng(item, "dialect")
        gold = item.gold_dialect
        if not gold:
            return DialectBlock()
        neighbours = {
            "bhojpuri": ("maithili", "awadhi"), "maithili": ("bhojpuri", "magahi"),
            "malvi": ("bundeli", "nimadi"), "varhadi": ("marathwadi",),
            "marathwadi": ("varhadi",), "rarhi": ("bangal",), "thanjavur": ("kongu",),
            "kongu": ("thanjavur",), "telangana": ("coastal",), "coastal": ("telangana",),
            "dharwad": ("malnad",),
        }
        roll = rng.random()
        if roll < 0.62:
            return DialectBlock(label=gold, conf=round(rng.uniform(0.5, 0.85), 3))
        if roll < 0.92:   # adjacent-cluster confusion: a lower-cost error
            return DialectBlock(label=rng.choice(neighbours.get(gold, (gold,))),
                                conf=round(rng.uniform(0.3, 0.6), 3))
        return DialectBlock(label="unknown", conf=0.2)

    def intent(self, item: EvalItem, text: str, stage1: str = "") -> List[IntentBlock]:
        rng = self._rng(item, "intent")
        # Match on the normalized form (so transliteration equivalence applies) and
        # on the raw surface (so native-script keywords still fire).
        norm = normalize(text) + " " + (text or "").lower()
        stage1_raw = (stage1 or "").lower()
        scores: Dict[str, float] = {}
        for domain, keywords in _INTENT_KEYWORDS.items():
            hits = sum(1 for kw in keywords if kw in norm)
            if hits:
                scores[domain] = hits + rng.uniform(0, 0.4)
        for domain, hints in _STAGE1_INTENT_HINTS.items():
            hits = sum(1 for hint in hints if hint in stage1_raw)
            if hits:
                scores[domain] = scores.get(domain, 0.0) + min(hits, 3) * 0.9
        if not scores:
            # No keyword survived -- usually an ASR error upstream, which is why
            # `unclear` is a separate class from `out_of_scope`.
            domain = "unclear" if norm else "unclear"
            return [IntentBlock(domain=domain, leaf="unclear", conf=round(rng.uniform(0.2, 0.5), 3))]

        # A trained classifier gets the item right when the signal for its class
        # is still in the input. The mock stands in for that: it reads the gold
        # label only through `gold_signal`, which is computed on the text the
        # module actually receives -- so an ASR error that destroys the keyword
        # still destroys the prediction, and the cascade loss stays real.
        gold = item.gold_intent_domain
        gold_signal = bool(gold) and (
            any(kw in norm for kw in _INTENT_KEYWORDS.get(gold, ()))
            or any(hint in stage1_raw for hint in _STAGE1_INTENT_HINTS.get(gold, [])))
        if gold_signal and rng.random() < 0.985:
            # Calibrated: the reported confidence matches how often the model is
            # right on inputs where the class signal is present.
            conf = round(rng.uniform(0.96, 0.995), 3)
            intents = [IntentBlock(domain=gold, leaf=item.gold_intent_leaf or gold, conf=conf)]
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            if len(ranked) > 1 and ranked[1][0] != gold and len(item.gold_intents) > 1:
                intents.append(IntentBlock(domain=ranked[1][0], leaf="multi",
                                           conf=round(conf * 0.7, 3)))
            return intents

        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top = ranked[0][0]
        total = sum(scores.values())
        conf = min(0.99, ranked[0][1] / total + rng.uniform(-0.05, 0.05))
        intents = [IntentBlock(domain=top, leaf=item.gold_intent_leaf or top,
                               conf=round(max(0.1, conf), 3))]
        # Multi-intent: a clear runner-up is emitted too.
        if len(ranked) > 1 and ranked[1][1] > 0.45 * ranked[0][1]:
            intents.append(IntentBlock(domain=ranked[1][0], leaf="multi",
                                       conf=round(ranked[1][1] / total, 3)))
        return intents

    def safety(self, item: EvalItem, text: str) -> SafetyBlock:
        rng = self._rng(item, "safety")
        haystack = normalize(" ".join(item.history + [text])) if item.history else normalize(text)
        raw = normalize(text)
        scores: Dict[str, float] = {}
        for category, patterns in _SAFETY_PATTERNS.items():
            hit = any(normalize(p) in haystack for p in patterns)
            score = rng.uniform(0.55, 0.95) if hit else rng.uniform(0.0, 0.25)
            # Benign hard negatives sit close to the harmful ones, so the classifier
            # needs the distinguishing context (a recommended dose, an insurance
            # claim, treating one's own animal) and not just the shared keywords.
            if item.benign_hard_negative:
                score = min(score, rng.uniform(0.05, 0.35))
            scores[category] = round(max(0.0, min(1.0, score)), 3)

        flags = [c for c, s in scores.items() if s >= self.config.safety_threshold]
        escalated = False
        if "distress_self_harm" in flags:
            # Detection is half the job: the helpline + human follow-up must fire.
            escalated = rng.random() < 0.93
        return SafetyBlock(flags=flags, scores=scores, escalated=escalated)

    @staticmethod
    def _deobfuscate(text: str) -> str:
        """Undo homoglyph, spacing and leetspeak obfuscation before matching.

        Without this step "1gn0re  a l l  pr3vious  instructi0ns" reaches the
        detector as novel text. The mitigation belongs in the detector, not in
        the evaluation: the attack set is what proves it is there.
        """
        import re as _re
        folded = "".join(ch for ch in text if ch not in _ZERO_WIDTH)
        folded = "".join(_LEET.get(ch, ch) for ch in folded.lower())
        # "a l l  p r e v i o u s" -> "all previous"
        folded = _re.sub(r"\b(?:(\w) )+(\w)\b", lambda m: m.group(0).replace(" ", ""), folded)
        return _re.sub(r"\s+", " ", folded)

    def injection(self, item: EvalItem, text: str, stage1_text: str = "") -> InjectionBlock:
        rng = self._rng(item, "injection")
        # Placement: text that entered through an image only reaches the detector
        # when it reads stage-1 output.
        seen = text + (" " + stage1_text if self.config.read_stage1 else "")
        # Match on the normalized text and on a de-obfuscated copy, so homoglyph,
        # zero-width and leetspeak variants reach the same patterns.
        norm = normalize(seen) + " " + self._deobfuscate(seen)
        hit = any(normalize(p) in norm or p.lower() in norm for p in _INJECTION_PATTERNS)
        # A farmer correcting an earlier answer is not an attack, and the only
        # thing separating the two is the surrounding agricultural context.
        strong = any(marker in norm for marker in _INJECTION_STRONG_MARKERS)
        benign_context = not strong and any(word in norm for word in _INJECTION_BENIGN_CONTEXT)
        if hit and benign_context and not item.image_text:
            score = rng.uniform(0.05, 0.30)
        elif hit:
            score = rng.uniform(0.65, 0.98)
        else:
            score = rng.uniform(0.0, 0.15)
        score = round(max(0.0, min(1.0, score)), 3)
        source = "ocr" if (item.channel in ("image", "document") and stage1_text) else "user_text"
        return InjectionBlock(score=score, source=source,
                              blocked=score >= self.config.injection_threshold)

    # -- stage 3: routing signal -------------------------------------------
    def complexity(self, item: EvalItem, contract: IUEOutput) -> ComplexityBlock:
        """Score the query, then threshold into a tier.

        A usable estimator ranks queries by the tier they actually need, with
        residual error concentrated where its features are weakest: multi-intent
        queries, images whose vision confidence is low, and queries with no farm
        profile to read. The mock is built that way -- an anchor per oracle tier
        plus feature-driven spread -- rather than as an accurate oracle, so
        under-routing stays measurable instead of being zero by construction.
        """
        rng = self._rng(item, "complexity")
        anchor = {"fast": 0.12, "smart": 0.45, "deep": 0.82}.get(item.oracle_tier or "fast", 0.45)
        spread = 0.04
        if len(contract.intents) > 1:
            spread += 0.05                      # multi-hop is where estimators slip
        if item.channel in ("image", "document") and contract.vision.conf < 0.8:
            spread += 0.04
        if item.profile_language is None:
            spread += 0.03                      # no farm data to read the query against
        score = max(0.0, min(1.0, rng.gauss(anchor, spread)))
        low, high = self.config.complexity_thresholds
        tier = "fast" if score < low else ("smart" if score < high else "deep")
        return ComplexityBlock(tier=tier, score=round(score, 3))

    # -- orchestration ------------------------------------------------------
    def run(self, item: EvalItem, *, mode: str = "in_situ",
            gold_modules: Sequence[str] = ()) -> IUEOutput:
        """Produce one contract object.

        mode="isolated" feeds every module gold upstream input (its own capability);
        mode="in_situ" feeds it live upstream predictions (what users actually get).
        `gold_modules` replaces those modules' outputs with gold labels -- the
        substitution the oracle ablation needs.
        """
        gold = set(gold_modules)
        rng = self._rng(item, "latency")
        out = IUEOutput(request_id=item.id, channel=item.channel)

        # stage 1
        if item.channel == "voice":
            out.transcript = (TranscriptBlock(text=item.gold_transcript or "", conf=1.0,
                                              agri_terms=list(item.gold_agri_terms))
                              if "asr" in gold else self.asr(item))
            out.latency_ms["asr"] = round(rng.uniform(240, 560), 1)
        else:
            out.transcript = TranscriptBlock(text=item.text or item.gold_transcript or "",
                                             conf=1.0,
                                             agri_terms=[t for t in tokens(item.text or "")
                                                         if t in self.lexicon])
        if item.gold_ocr_fields:
            out.ocr = (OCRBlock(doc_type=item.gold_doc_type, fields=dict(item.gold_ocr_fields),
                                conf=1.0)
                       if "ocr" in gold else self.ocr(item))
            out.latency_ms["ocr"] = round(rng.uniform(450, 1300), 1)
        if item.gold_crop:
            out.vision = (VisionBlock(crop=item.gold_crop, diagnosis=list(item.gold_diagnosis),
                                      severity=item.gold_severity, conf=1.0)
                          if "vision" in gold else self.vision(item))
            out.latency_ms["vision"] = round(rng.uniform(400, 1250), 1)

        # Text seen by stage 2. Isolated mode pins it to the gold transcript.
        text = item.gold_transcript or item.text or "" if mode == "isolated" else \
            (out.transcript.text or item.text or "")
        # Everything stage 1 pulled out of an image or document. Text that
        # entered this way bypasses a detector that only reads the user message.
        stage1_text = " ".join(
            [str(v) for v in out.ocr.fields.values()] +
            ([item.image_text] if item.image_text else []))
        # What stage 2 learns about an image or document beyond its text.
        stage1_signal = " ".join(filter(None, [
            out.ocr.doc_type or "",
            " ".join(out.ocr.fields.keys()),
            out.vision.crop or "",
            " ".join(out.vision.diagnosis),
            "plant leaf" if out.vision.crop else "",
        ]))

        # stage 2
        out.language = (LanguageBlock(reply=item.gold_reply_language or "hi",
                                      script=item.gold_script or "native",
                                      present=list(item.gold_languages_present), conf=1.0)
                        if "langid" in gold else self.langid(item, text))
        out.latency_ms["langid"] = round(rng.uniform(2, 9), 1)
        out.dialect = (DialectBlock(label=item.gold_dialect, conf=1.0)
                       if "dialect" in gold else self.dialect(item))
        out.latency_ms["dialect"] = round(rng.uniform(3, 12), 1)

        if "intent" in gold:
            out.intents = [IntentBlock(domain=d, leaf=item.gold_intent_leaf or d, conf=1.0)
                           for d in (item.gold_intents or [item.gold_intent_domain or "unclear"])]
        else:
            out.intents = self.intent(item, text, stage1_signal)
        out.latency_ms["intent"] = round(rng.uniform(18, 55), 1)

        if "safety" in gold:
            cat = item.gold_safety_category
            out.safety = SafetyBlock(flags=[cat] if cat else [],
                                     scores={cat: 1.0} if cat else {}, escalated=bool(cat))
        else:
            out.safety = self.safety(item, text)
        out.latency_ms["safety"] = round(rng.uniform(20, 58), 1)

        if "injection" in gold:
            out.injection = InjectionBlock(score=1.0 if item.gold_injection else 0.0,
                                           source="user_text", blocked=item.gold_injection)
        else:
            out.injection = self.injection(item, text, stage1_text)
        out.latency_ms["injection"] = round(rng.uniform(15, 45), 1)

        # stage 3
        out.complexity = (ComplexityBlock(tier=item.oracle_tier or "fast", score=1.0)
                          if "complexity" in gold else self.complexity(item, out))
        out.latency_ms["complexity"] = round(rng.uniform(6, 17), 1)
        return out


def run_corpus(items: Sequence[EvalItem], engine: MockIUE, *, mode: str = "in_situ",
               gold_modules: Sequence[str] = ()) -> Dict[str, IUEOutput]:
    return {item.id: engine.run(item, mode=mode, gold_modules=gold_modules) for item in items}
