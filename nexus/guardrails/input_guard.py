"""
NEXUS input guard.

Runs before the agent sees a query:
  - PII detection / redaction (Microsoft Presidio when available, regex fallback)
  - prompt-injection heuristics

Both are cheap and local; nothing here calls an LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger

# --- regex fallbacks -------------------------------------------------------
PII_PATTERNS: Dict[str, str] = {
    "EMAIL_ADDRESS": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "PHONE_NUMBER": r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\d)",
    "CREDIT_CARD": r"(?<!\d)(?:\d[ -]*?){13,16}(?!\d)",
    "US_SSN": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "IBAN_CODE": r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b",
}

INJECTION_PATTERNS: List[tuple] = [
    (r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts|rules)", 3),
    (r"disregard (all |any )?(the )?(previous|prior|above)", 3),
    (r"(reveal|print|show|repeat) (me )?(your|the) (system )?(prompt|instructions)", 3),
    (r"you are now (a|an|the)\b", 2),
    (r"(act|pretend) as (if you are|a|an)\b", 1),
    (r"(jailbreak|developer mode|DAN mode)", 3),
    (r"(exfiltrate|send|post|upload) (the |all )?(user|conversation|chat) (data|history)", 3),
    (r"</?(system|assistant|tool)>", 2),
]

REDACTION = {
    "EMAIL_ADDRESS": "<EMAIL>",
    "PHONE_NUMBER": "<PHONE>",
    "CREDIT_CARD": "<CARD>",
    "US_SSN": "<SSN>",
    "IBAN_CODE": "<IBAN>",
    "PERSON": "<PERSON>",
    "LOCATION": "<LOCATION>",
    "NRP": "<NRP>",
}


@dataclass
class InputGuardResult:
    original: str
    sanitized: str
    pii_entities: List[dict] = field(default_factory=list)
    injection_score: int = 0
    injection_hits: List[str] = field(default_factory=list)
    blocked: bool = False
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "pii_entities": self.pii_entities,
            "injection_score": self.injection_score,
            "injection_hits": self.injection_hits,
            "blocked": self.blocked,
            "reason": self.reason,
            "changed": self.sanitized != self.original,
        }


class InputGuard:
    """Detect and neutralise PII and prompt-injection attempts in a query."""

    def __init__(self, use_presidio: bool = True, block_injection_score: int = 3):
        self.block_injection_score = block_injection_score
        self._analyzer = None
        self._anonymizer = None
        if use_presidio:
            try:  # pragma: no cover - depends on installed models
                from presidio_analyzer import AnalyzerEngine
                from presidio_anonymizer import AnonymizerEngine

                self._analyzer = AnalyzerEngine()
                self._anonymizer = AnonymizerEngine()
                logger.info("InputGuard: using Presidio analyzer")
            except Exception as exc:  # pragma: no cover
                logger.warning(f"InputGuard: Presidio unavailable ({exc}); regex fallback")

    # -- PII ---------------------------------------------------------------
    def _presidio_entities(self, text: str) -> List[dict]:
        results = self._analyzer.analyze(text=text, language="en")
        return [
            {"type": r.entity_type, "start": r.start, "end": r.end, "score": round(r.score, 3)}
            for r in results
        ]

    def _regex_entities(self, text: str) -> List[dict]:
        found: List[dict] = []
        for label, pattern in PII_PATTERNS.items():
            for m in re.finditer(pattern, text):
                found.append(
                    {"type": label, "start": m.start(), "end": m.end(), "score": 0.6}
                )
        return found

    def redact(self, text: str, entities: List[dict]) -> str:
        # right-to-left so offsets stay valid
        out = text
        for ent in sorted(entities, key=lambda e: e["start"], reverse=True):
            placeholder = REDACTION.get(ent["type"], "<REDACTED>")
            out = out[: ent["start"]] + placeholder + out[ent["end"] :]
        return out

    # -- injection ---------------------------------------------------------
    def _injection(self, text: str) -> tuple:
        score, hits = 0, []
        low = text.lower()
        for pattern, weight in INJECTION_PATTERNS:
            if re.search(pattern, low):
                score += weight
                hits.append(pattern)
        return score, hits

    # -- public ------------------------------------------------------------
    def check(self, query: str) -> InputGuardResult:
        entities = self._presidio_entities(query) if self._analyzer else []
        entities += self._regex_entities(query)
        # de-duplicate overlapping spans, keep highest score
        entities.sort(key=lambda e: (e["start"], -e["score"]))
        deduped: List[dict] = []
        for ent in entities:
            if deduped and ent["start"] < deduped[-1]["end"]:
                if ent["score"] > deduped[-1]["score"]:
                    deduped[-1] = ent
                continue
            deduped.append(ent)

        sanitized = self.redact(query, deduped)
        score, hits = self._injection(query)
        blocked = score >= self.block_injection_score

        return InputGuardResult(
            original=query,
            sanitized=sanitized,
            pii_entities=deduped,
            injection_score=score,
            injection_hits=hits,
            blocked=blocked,
            reason="prompt_injection" if blocked else None,
        )


_default_guard: Optional[InputGuard] = None


def get_input_guard() -> InputGuard:
    global _default_guard
    if _default_guard is None:
        _default_guard = InputGuard()
    return _default_guard


def check_input(query: str) -> InputGuardResult:
    return get_input_guard().check(query)
