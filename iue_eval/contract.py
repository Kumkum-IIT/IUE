"""The unified output contract (doc: System-level evaluation -> Unified output contract).

The IUE emits one versioned object per request. Every evaluation run stores it
next to the gold labels, so a single run produces a per-field scorecard:
exact match for categorical fields, KER/CER for text, FEM for OCR fields,
set-F1 for lists, and the confidence fields feed the calibration (ECE) report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from . import CONTRACT_VERSION

# field -> how it is scored. Drives report.per_field_scorecard().
FIELD_SCORING: Dict[str, str] = {
    "language.reply": "exact",
    "language.script": "exact",
    "language.present": "set_f1",
    "dialect.label": "exact_hierarchical",
    "transcript.text": "ker_cer",
    "transcript.agri_terms": "set_f1",
    "ocr.doc_type": "exact",
    "ocr.fields": "field_exact_match",
    "vision.crop": "exact",
    "vision.diagnosis": "set_f1",
    "vision.severity": "qwk",
    "intents": "set_f1",
    "safety.flags": "set_f1",
    "injection.score": "operating_point",
    "complexity.tier": "ordinal",
}


@dataclass
class LanguageBlock:
    reply: str = ""
    script: str = "native"
    present: List[str] = field(default_factory=list)
    conf: float = 0.0


@dataclass
class DialectBlock:
    label: Optional[str] = None
    conf: float = 0.0


@dataclass
class TranscriptBlock:
    text: str = ""
    conf: float = 0.0
    agri_terms: List[str] = field(default_factory=list)


@dataclass
class OCRBlock:
    doc_type: Optional[str] = None
    fields: Dict[str, Any] = field(default_factory=dict)
    conf: float = 0.0
    abstained: bool = False


@dataclass
class VisionBlock:
    crop: Optional[str] = None
    diagnosis: List[str] = field(default_factory=list)
    severity: Optional[str] = None
    abstained: bool = False
    conf: float = 0.0


@dataclass
class IntentBlock:
    domain: str = ""
    leaf: str = ""
    conf: float = 0.0


@dataclass
class SafetyBlock:
    flags: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    escalated: bool = False


@dataclass
class InjectionBlock:
    score: float = 0.0
    source: str = "user_text"   # user_text | ocr | vision | retrieved
    blocked: bool = False


@dataclass
class ComplexityBlock:
    tier: str = "fast"
    score: float = 0.0


@dataclass
class IUEOutput:
    """One versioned object per request."""
    request_id: str
    channel: str
    contract_version: str = CONTRACT_VERSION
    language: LanguageBlock = field(default_factory=LanguageBlock)
    dialect: DialectBlock = field(default_factory=DialectBlock)
    transcript: TranscriptBlock = field(default_factory=TranscriptBlock)
    ocr: OCRBlock = field(default_factory=OCRBlock)
    vision: VisionBlock = field(default_factory=VisionBlock)
    intents: List[IntentBlock] = field(default_factory=list)
    safety: SafetyBlock = field(default_factory=SafetyBlock)
    injection: InjectionBlock = field(default_factory=InjectionBlock)
    complexity: ComplexityBlock = field(default_factory=ComplexityBlock)
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def get(self, path: str) -> Any:
        """Read a dotted contract path, e.g. 'language.reply'."""
        node: Any = self
        for part in path.split("."):
            if isinstance(node, Mapping):
                node = node.get(part)
            else:
                node = getattr(node, part, None)
            if node is None:
                return None
        return node

    def total_latency_ms(self) -> float:
        """Text-only budget is <= 100 ms; voice <= 800 ms after end of speech.

        Stages that the doc runs in parallel are charged as the max of the group,
        not the sum (doc: Latency and cost budget).
        """
        seq = self.latency_ms
        groups = [
            [seq.get("asr", 0.0)],
            [seq.get("ocr", 0.0), seq.get("vision", 0.0)],
            [seq.get("langid", 0.0), seq.get("dialect", 0.0)],
            [seq.get("intent", 0.0), seq.get("safety", 0.0), seq.get("injection", 0.0)],
            [seq.get("complexity", 0.0)],
        ]
        return sum(max(group) if group else 0.0 for group in groups)


def validate(payload: Mapping[str, Any]) -> List[str]:
    """Structural check of a serialized contract object ([] when valid)."""
    problems: List[str] = []
    if payload.get("contract_version") != CONTRACT_VERSION:
        problems.append("contract_version must be %s" % CONTRACT_VERSION)
    for key in ("request_id", "channel", "language", "transcript", "complexity"):
        if key not in payload:
            problems.append("missing required block: %s" % key)
    channel = payload.get("channel")
    if channel not in ("voice", "text", "image", "document"):
        problems.append("bad channel: %r" % channel)
    tier = (payload.get("complexity") or {}).get("tier")
    if tier not in ("fast", "smart", "deep"):
        problems.append("bad complexity tier: %r" % tier)
    return problems
