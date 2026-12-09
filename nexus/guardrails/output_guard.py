"""
NEXUS output guard.

Runs after the agent produces an answer, before the user sees it:
  - groundedness / faithfulness scoring of each answer sentence against the
    retrieved context (the "0.75 faithfulness gate")
  - unsupported-number detection (financial answers live and die on figures)
  - PII leakage redaction on the way out

Deliberately lexical: no LLM judge, so the gate is cheap, deterministic and
runs on every request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from guardrails.input_guard import get_input_guard

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their",
    "they", "we", "you", "he", "she", "which", "who", "what", "when", "where",
    "how", "why", "not", "no", "do", "does", "did", "has", "have", "had", "can",
    "could", "should", "would", "may", "might", "will", "about", "also", "such",
    "into", "over", "under", "between", "per", "both", "each", "more", "most",
}

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")
NUM_RE = re.compile(r"\$?\d[\d,.]*\s?(?:%|percent|million|billion|bn|mn|k)?")


def _tokens(text: str) -> set:
    return {w.lower() for w in WORD_RE.findall(text or "") if w.lower() not in STOPWORDS}


SCALES = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "k": 1e3,
          "percent": 1.0, "%": 1.0, "": 1.0}


def _numbers(text: str) -> set:
    """Numeric values, normalised so $177,556 million and $177.6 billion compare equal."""
    out = set()
    for raw in NUM_RE.findall(text or ""):
        cleaned = raw.replace("$", "").replace(",", "").replace(" ", "").lower()
        m = re.match(r"^(\d+(?:\.\d+)?)(%|percent|million|billion|bn|mn|k)?$", cleaned)
        if not m:
            continue
        try:
            value = float(m.group(1)) * SCALES.get(m.group(2) or "", 1.0)
        except ValueError:
            continue
        out.add(round(value, 2))
    return out


def _number_supported(number, ctx_values: set) -> bool:
    """True when the figure appears in context, allowing rounding (0.5%) and unit scaling."""
    if number in ctx_values:
        return True
    for candidate in ctx_values:
        if candidate == 0:
            continue
        if abs(candidate - number) / max(abs(candidate), 1.0) <= 0.005:
            return True
        # filings print tables "in millions" or "in thousands": 58,471 in the table is $58,471 million
        for scale in (1e3, 1e6, 1e9):
            scaled = candidate * scale
            if abs(scaled - number) / max(abs(scaled), 1.0) <= 0.001:
                return True
    return False


META_RE = re.compile(
    r"^(i have (successfully )?(gathered|retrieved|found|located|identified|pulled)|i found|based on the (provided|retrieved)|according to the (provided|retrieved)"
    r"|here (is|are)|let me know|i hope this|sure[,!]|certainly[,!]|the (following|above) (information|figures))",
    re.I,
)


def strip_meta(answer: str) -> str:
    """Drop lead-in / sign-off sentences that talk about the assistant instead of the documents."""
    kept = [s for s in split_sentences(answer) if not META_RE.match(s)]
    return " ".join(kept) if kept else (answer or "")


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


@dataclass
class SentenceScore:
    sentence: str
    support: float
    missing_numbers: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "sentence": self.sentence,
            "support": round(self.support, 3),
            "missing_numbers": self.missing_numbers,
        }


@dataclass
class OutputGuardResult:
    faithfulness: float
    grounded: bool
    threshold: float
    unsupported_sentences: List[dict] = field(default_factory=list)
    sanitized_answer: str = ""
    pii_redacted: List[dict] = field(default_factory=list)
    citation_pages: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness, 3),
            "grounded": self.grounded,
            "threshold": self.threshold,
            "unsupported_sentences": self.unsupported_sentences,
            "pii_redacted": self.pii_redacted,
            "citation_pages": self.citation_pages,
        }


class OutputGuard:
    """Score how well an answer is supported by the retrieved context."""

    #: a sentence counts as supported when at least this share of its content
    #: tokens appear in the retrieved context and none of its figures are missing
    sentence_support = 0.5

    def __init__(self, threshold: float = 0.75, redact_pii: bool = True):
        self.threshold = threshold
        self.redact_pii = redact_pii

    def score_sentences(self, answer: str, contexts: Iterable[str]) -> List[SentenceScore]:
        ctx_text = " ".join(c or "" for c in contexts)
        ctx_tokens = _tokens(ctx_text)
        ctx_numbers = _numbers(ctx_text)
        scores: List[SentenceScore] = []
        for sentence in split_sentences(answer):
            if META_RE.match(sentence):
                continue
            toks = _tokens(sentence)
            if not toks:
                continue
            support = len(toks & ctx_tokens) / len(toks)
            missing = sorted(str(n) for n in _numbers(sentence) if not _number_supported(n, ctx_numbers))
            if missing:
                # a figure that appears nowhere in the context cannot be grounded
                support *= 0.5
            scores.append(SentenceScore(sentence=sentence, support=support, missing_numbers=missing))
        return scores

    def check(
        self,
        answer: str,
        contexts: Iterable[str],
        contexts_with_pages: Optional[Iterable[dict]] = None,
    ) -> OutputGuardResult:
        scores = self.score_sentences(answer, contexts)
        # faithfulness = share of answer sentences that the context actually supports,
        # so one well-grounded sentence cannot carry a fabricated one
        supported = [s for s in scores if s.support >= self.sentence_support and not s.missing_numbers]
        faithfulness = (len(supported) / len(scores)) if scores else 0.0
        unsupported = [s.to_dict() for s in scores if s not in supported]

        sanitized = strip_meta(answer)
        redacted: List[dict] = []
        if self.redact_pii:
            guard = get_input_guard()
            result = guard.check(answer)
            if result.pii_entities:
                sanitized = result.sanitized
                redacted = result.pii_entities

        pages: List[int] = []
        for row in contexts_with_pages or []:
            page = row.get("page_number") or row.get("page")
            if page and page not in pages:
                pages.append(page)

        return OutputGuardResult(
            faithfulness=faithfulness,
            grounded=faithfulness >= self.threshold,
            threshold=self.threshold,
            unsupported_sentences=unsupported,
            sanitized_answer=sanitized,
            pii_redacted=redacted,
            citation_pages=sorted(pages),
        )


_default_guard: Optional[OutputGuard] = None


def get_output_guard() -> OutputGuard:
    global _default_guard
    if _default_guard is None:
        from config import settings

        _default_guard = OutputGuard(threshold=getattr(settings, "faithfulness_threshold", 0.75))
    return _default_guard


def check_output(answer: str, contexts, contexts_with_pages=None) -> OutputGuardResult:
    return get_output_guard().check(answer, contexts, contexts_with_pages)
