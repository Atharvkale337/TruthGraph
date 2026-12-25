from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

_DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|can't|won't|removed|deprecated|disabled)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_@.-]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class NLIScores:
    """Probability triple output by a local NLI cross-encoder."""

    entailment: float
    neutral: float
    contradiction: float


@runtime_checkable
class NLIVerifier(Protocol):
    """Contract for premise-hypothesis Natural Language Inference scoring."""

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Return entailment, neutral, and contradiction scores for (premise, hypothesis)."""
        ...

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Return entailment, neutral, and contradiction scores for a batch of pairs."""
        ...


def _split_oversized_unit(unit: str, window_tokens: int, overlap_tokens: int) -> list[str]:
    words = unit.split()
    if len(words) <= window_tokens:
        return [unit]
    stride = window_tokens - overlap_tokens
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + window_tokens
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += stride
    return chunks


def _split_into_units(text: str, window_tokens: int, overlap_tokens: int) -> list[str]:
    units: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        para = paragraph.strip()
        if not para:
            continue
        for piece in _SENTENCE_SPLIT_RE.split(para):
            cleaned = piece.strip()
            if cleaned:
                units.extend(_split_oversized_unit(cleaned, window_tokens, overlap_tokens))
    return units


def window_text(
    text: str,
    window_tokens: int = 300,
    overlap_tokens: int = 60,
) -> list[str]:
    """Split long text into overlapping sentence-aware windows bounded by `window_tokens`."""
    if window_tokens <= 0:
        raise ValueError("window_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < window_tokens")

    cleaned = text.strip()
    if not cleaned:
        return []

    units = _split_into_units(cleaned, window_tokens, overlap_tokens)
    if not units:
        return []

    windows: list[str] = []
    current: list[tuple[str, int]] = []
    current_tokens = 0

    for unit in units:
        unit_len = len(unit.split())
        if current and current_tokens + unit_len > window_tokens:
            windows.append(" ".join(item[0] for item in current))
            overlap: list[tuple[str, int]] = []
            overlap_len = 0
            for prev_unit, prev_len in reversed(current):
                if overlap_len + prev_len > overlap_tokens:
                    break
                overlap.append((prev_unit, prev_len))
                overlap_len += prev_len
            overlap.reverse()
            # Drop oldest overlap items if needed so the incoming unit always fits.
            while overlap and overlap_len + unit_len > window_tokens:
                _, dropped_len = overlap.pop(0)
                overlap_len -= dropped_len
            current = overlap
            current_tokens = overlap_len

        current.append((unit, unit_len))
        current_tokens += unit_len

    if current:
        windows.append(" ".join(item[0] for item in current))
    return windows


class DebertaNLIVerifier:
    """Local HuggingFace DeBERTa NLI cross-encoder with lazy dependency and model loading."""

    def __init__(
        self,
        model_name: str = _DEFAULT_NLI_MODEL,
        *,
        max_length: int = 512,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "DebertaNLIVerifier requires the optional ML dependencies. "
                "Install them with: pip install -e '.[ml]'"
            ) from exc

        self.model_name = model_name
        self._max_length = max_length
        self._torch: Any = torch
        self._tokenizer_cls: Any = AutoTokenizer
        self._model_cls: Any = AutoModelForSequenceClassification
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_indices: dict[str, int] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        self._tokenizer = self._tokenizer_cls.from_pretrained(self.model_name)
        self._model = self._model_cls.from_pretrained(self.model_name)
        self._model.eval()
        raw_map = getattr(self._model.config, "id2label", None) or {
            0: "entailment",
            1: "neutral",
            2: "contradiction",
        }
        indices = {str(label).lower(): int(idx) for idx, label in raw_map.items()}
        for required in ("entailment", "neutral", "contradiction"):
            if required not in indices:
                raise ValueError(
                    f"Model {self.model_name!r} id2label missing {required!r}: {raw_map}"
                )
        self._label_indices = indices

    def chunk_premise(
        self,
        premise: str,
        hypothesis: str,
        overlap_tokens: int = 60,
    ) -> list[str]:
        """Slice premise by subword token IDs to fit within max_length alongside hypothesis."""
        cleaned = premise.strip()
        if not cleaned:
            return []
        if self._tokenizer is None:
            self._ensure_loaded()
        hyp_ids = self._tokenizer.encode(hypothesis, add_special_tokens=False)
        prem_ids = self._tokenizer.encode(cleaned, add_special_tokens=False)
        if not prem_ids:
            return []
        budget = max(64, self._max_length - len(hyp_ids) - 4)
        stride = max(1, budget - overlap_tokens)
        chunks: list[str] = []
        start = 0
        while start < len(prem_ids):
            end = start + budget
            decoded = self._tokenizer.decode(
                prem_ids[start:end], skip_special_tokens=True
            ).strip()
            if decoded:
                chunks.append(decoded)
            if end >= len(prem_ids):
                break
            start += stride
        return chunks

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Score (premise, hypothesis) pairs in batches of 16 without premise truncation."""
        if not pairs:
            return []
        self._ensure_loaded()
        assert self._label_indices is not None
        entail_idx = self._label_indices["entailment"]
        neutral_idx = self._label_indices["neutral"]
        contra_idx = self._label_indices["contradiction"]
        batch_size = 16
        results: list[NLIScores] = []
        with self._torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                premises = [premise for premise, _ in batch]
                hypotheses = [hypothesis for _, hypothesis in batch]
                encoded = self._tokenizer(
                    premises,
                    hypotheses,
                    return_tensors="pt",
                    truncation="only_first",
                    padding=True,
                    max_length=self._max_length,
                )
                outputs = self._model(**encoded)
                probs_batch = self._torch.softmax(outputs.logits, dim=-1)
                for row in probs_batch:
                    probs = row.tolist()
                    results.append(
                        NLIScores(
                            entailment=float(probs[entail_idx]),
                            neutral=float(probs[neutral_idx]),
                            contradiction=float(probs[contra_idx]),
                        )
                    )
        return results

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Score a single (premise, hypothesis) pair without silent premise truncation."""
        return self.score_pairs([(premise, hypothesis)])[0]


def chunk_premise_for_verifier(
    premise: str,
    hypothesis: str,
    verifier: NLIVerifier,
    window_tokens: int = 300,
    overlap_tokens: int = 60,
) -> list[str]:
    """Use verifier subword chunking when available, else word-based overlapping windows."""
    chunk_fn = getattr(verifier, "chunk_premise", None)
    if callable(chunk_fn):
        return chunk_fn(premise, hypothesis, overlap_tokens=overlap_tokens)
    return window_text(premise, window_tokens=window_tokens, overlap_tokens=overlap_tokens)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


class MockNLIVerifier:
    """Deterministic NLI verifier for unit tests, CI smoke runs, and offline evals."""

    def __init__(
        self,
        scorer: Callable[[str, str], NLIScores] | None = None,
        *,
        default_scores: NLIScores | None = None,
        model_name: str = "mock-nli",
    ) -> None:
        self.model_name = model_name
        self._scorer = scorer
        self._default_scores = default_scores
        self.calls: list[tuple[str, str]] = []

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Record the pair and return scripted, default, or lexical-overlap mock scores."""
        self.calls.append((premise, hypothesis))
        if self._scorer is not None:
            return self._scorer(premise, hypothesis)
        if self._default_scores is not None:
            return self._default_scores

        hyp_tokens = _content_tokens(hypothesis)
        if not hyp_tokens:
            return NLIScores(entailment=0.0, neutral=1.0, contradiction=0.0)
        prem_tokens = _content_tokens(premise)
        coverage = len(hyp_tokens & prem_tokens) / len(hyp_tokens)
        prem_neg = bool(_NEGATION_RE.search(premise))
        hyp_neg = bool(_NEGATION_RE.search(hypothesis))
        if coverage >= 0.4 and prem_neg != hyp_neg:
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        if coverage >= 0.8:
            return NLIScores(entailment=0.88, neutral=0.09, contradiction=0.03)
        if coverage >= 0.4:
            return NLIScores(entailment=0.55, neutral=0.35, contradiction=0.10)
        return NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Score a batch of (premise, hypothesis) pairs in order."""
        return [self.score_pair(premise, hypothesis) for premise, hypothesis in pairs]
