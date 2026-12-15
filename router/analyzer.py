"""Prompt complexity analysis.

The analyzer deliberately uses cheap, deterministic signals so that routing
adds single-digit milliseconds rather than another model call.  Three signals
are blended:

* normalised Shannon entropy of the tiktoken token distribution
* prompt length relative to a configurable cap
* reasoning / simple-language cue regexes

The output is stable and JSON serialisable, which makes it easy to log and to
calibrate against a labelled golden set.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np

try:  # pragma: no cover - exercised only when the optional dependency is absent
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]


REASONING_PATTERN = re.compile(
    r"""
    \b(
        prove|proof|derive|derivation|analy[sz]e|analysis|
        compare|comparison|step[- ]by[- ]step|why|how\s+does|
        root\s+cause|code|implement|debug|architect|architecture|
        design|trade[- ]?offs?|optimi[sz]e|algorithm|
        evaluate|reason|calculate|complexity
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

SIMPLE_PATTERN = re.compile(
    r"""
    \b(
        hi|hello|hey|thanks?|thank\s+you|what\s+is|who\s+is|
        who\s+are|define|translat(?:e|ion)|summari[sz]e|
        list|show\s+me
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


class ComplexityResult(TypedDict):
    score: float
    entropy: float
    tokens: int
    reasoning_hits: int
    simple_hits: int
    length_score: float
    cue_score: float


@dataclass(frozen=True, slots=True)
class _Tokenizer:
    """Small tiktoken wrapper with a deterministic offline fallback."""

    encoding_name: str
    _encoding: Any = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        encoding = None
        if tiktoken is not None:
            try:
                encoding = tiktoken.get_encoding(self.encoding_name)
            except Exception:
                # A missing BPE cache should degrade gracefully rather than
                # taking the gateway down on a cold start.
                encoding = None

        object.__setattr__(self, "_encoding", encoding)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self._encoding is not None:
            # Do not raise on user-supplied strings containing tokens such as
            # "<|endoftext|>"; they are ordinary text at this layer.
            return self._encoding.encode(text, disallowed_special=())
        return [hash(token) & 0x7FFFFFFF for token in _FALLBACK_TOKEN_RE.findall(text)]


_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class ComplexityAnalyzer:
    """Compute a bounded 0..1 complexity score for a prompt."""

    def __init__(
        self,
        *,
        encoding_name: str = "cl100k_base",
        length_cap_tokens: int = 500,
        weight_entropy: float = 0.35,
        weight_length: float = 0.25,
        weight_cues: float = 0.40,
    ) -> None:
        if length_cap_tokens < 1:
            raise ValueError("length_cap_tokens must be >= 1")
        total_weight = weight_entropy + weight_length + weight_cues
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError("complexity weights must sum to 1.0")

        self._tokenizer = _Tokenizer(encoding_name)
        self._length_cap = float(length_cap_tokens)
        self._weights = (weight_entropy, weight_length, weight_cues)

    @classmethod
    def from_settings(cls, settings: Any) -> ComplexityAnalyzer:
        return cls(
            encoding_name=settings.tiktoken_encoding,
            length_cap_tokens=settings.length_cap_tokens,
            weight_entropy=settings.weight_entropy,
            weight_length=settings.weight_length,
            weight_cues=settings.weight_cues,
        )

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text))

    def score(self, prompt: str) -> ComplexityResult:
        """Return routing signals for ``prompt``.

        Entropy is measured over the empirical token distribution and divided
        by the maximum entropy for the observed sequence length.  This gives a
        stable 0..1 value where repeated or predictable text is low and
        all-distinct text is high.
        """

        text = prompt or ""
        token_ids = self._tokenizer.encode(text)
        tokens = len(token_ids)

        if tokens == 0:
            entropy = 0.0
        else:
            counts = np.unique(np.asarray(token_ids, dtype=np.int64), return_counts=True)[1]
            probabilities = counts.astype(np.float64) / float(tokens)
            raw_entropy = float(-(probabilities * np.log2(probabilities)).sum())
            # Normalise by the maximum entropy achievable for this sequence
            # length.  A prompt with all-distinct tokens therefore scores 1.0,
            # while repeated or highly predictable text scores lower.
            max_entropy = math.log2(max(2, tokens))
            entropy = max(0.0, min(1.0, raw_entropy / max_entropy))

        length_score = min(tokens / self._length_cap, 1.0)

        reasoning_hits = len(REASONING_PATTERN.findall(text))
        simple_hits = len(SIMPLE_PATTERN.findall(text))

        # One strong cue is meaningful; additional cues increase confidence.
        # Simple-language cues are a penalty rather than a hard veto, because
        # prompts such as "summarize the trade-offs" often contain both.
        if reasoning_hits:
            reasoning_signal = min(1.0, 0.55 + 0.20 * (reasoning_hits - 1))
        else:
            reasoning_signal = 0.0

        simple_signal = (
            min(1.0, 0.50 + 0.20 * (simple_hits - 1)) if simple_hits else 0.0
        )

        cue_score = max(0.0, min(1.0, reasoning_signal - 0.35 * simple_signal))

        entropy_weight, length_weight, cue_weight = self._weights
        score = (
            entropy_weight * entropy
            + length_weight * length_score
            + cue_weight * cue_score
        )
        score = max(0.0, min(1.0, score))

        return ComplexityResult(
            score=round(score, 4),
            entropy=round(entropy, 4),
            tokens=tokens,
            reasoning_hits=reasoning_hits,
            simple_hits=simple_hits,
            length_score=round(length_score, 4),
            cue_score=round(cue_score, 4),
        )
