from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Literal

from truthgraph.ml.nli import NLIScores, NLIVerifier, chunk_premise_for_verifier
from truthgraph.retrieval.hybrid import RetrievedSection
from truthgraph.verification.symbols import verify_code_symbols

VerdictLabel = Literal["supported", "contradicted", "uncertain", "unsupported", "conflicting"]

_SINGLE_WINDOW_TOKENS = 300
_SINGLE_WINDOW_OVERLAP = 60
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9_@.-]+")


@dataclass(frozen=True, slots=True)
class VerificationThresholds:
    """Three-zone NLI probability cutoffs for claim verification."""

    t_support: float = 0.70
    t_contradict: float = 0.70
    t_uncertain: float = 0.45
    contradiction_margin: float = 0.15


@dataclass(frozen=True, slots=True)
class EvidenceMatch:
    """Re-derived section-level provenance evidence produced by the verification gate."""

    section_id: uuid.UUID
    source_id: uuid.UUID
    section_key: str
    version_id: str
    nli_label: Literal["entailment", "contradiction"]
    score: float


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """Unified verdict returned by windowed NLI + code-symbol + conflict verification."""

    verdict: VerdictLabel
    best_entailment: float
    best_contradiction: float
    evidence_matches: list[EvidenceMatch]
    conflicting_section_ids: list[uuid.UUID]


def _trim_window_for_pair(window: str, claim_text: str, max_words: int) -> str:
    words = window.split()
    if len(words) <= max_words:
        return window
    claim_tokens = set(_WORD_RE.findall(claim_text.lower()))
    sentences = [
        piece.strip() for piece in _SENTENCE_SPLIT_RE.split(window.strip()) if piece.strip()
    ]
    if len(sentences) <= 1:
        return " ".join(words[:max_words])

    scored: list[tuple[int, int, str, int]] = []
    for idx, sent in enumerate(sentences):
        sent_tokens = set(_WORD_RE.findall(sent.lower()))
        overlap = len(sent_tokens & claim_tokens)
        scored.append((overlap, idx, sent, len(sent.split())))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, str]] = []
    used_words = 0
    for _overlap, idx, sent, sent_len in scored:
        if used_words + sent_len <= max_words:
            chosen.append((idx, sent))
            used_words += sent_len
    if not chosen:
        return " ".join(scored[0][2].split()[:max_words])
    chosen.sort(key=lambda item: item[0])
    return " ".join(sent for _, sent in chosen)


def _budget_pair_windows(first: str, second: str, claim_text: str) -> tuple[str, str]:
    len1 = len(first.split())
    len2 = len(second.split())
    if len1 + len2 <= _SINGLE_WINDOW_TOKENS:
        return first, second
    half = _SINGLE_WINDOW_TOKENS // 2
    cap1 = half if len2 >= half else _SINGLE_WINDOW_TOKENS - len2
    cap2 = half if len1 >= half else _SINGLE_WINDOW_TOKENS - len1
    return (
        _trim_window_for_pair(first, claim_text, cap1),
        _trim_window_for_pair(second, claim_text, cap2),
    )


def _score_pairs(
    verifier: NLIVerifier,
    pairs: list[tuple[str, str]],
) -> list[NLIScores]:
    score_batch = getattr(verifier, "score_pairs", None)
    if callable(score_batch):
        return score_batch(pairs)
    return [verifier.score_pair(premise, hypothesis) for premise, hypothesis in pairs]


def _score_section(
    section: RetrievedSection,
    claim_text: str,
    verifier: NLIVerifier,
    thresholds: VerificationThresholds,
) -> tuple[float, float]:
    full_text = (
        f"{section.title}\n\n{section.content}".strip() if section.title else section.content
    )
    windows = chunk_premise_for_verifier(
        full_text,
        claim_text,
        verifier,
        window_tokens=_SINGLE_WINDOW_TOKENS,
        overlap_tokens=_SINGLE_WINDOW_OVERLAP,
    )
    if not windows:
        return 0.0, 0.0

    batch_scores = _score_pairs(verifier, [(window, claim_text) for window in windows])
    scored_windows: list[tuple[int, float, str]] = []
    best_entail = 0.0
    best_contra = 0.0
    for idx, (window, scores) in enumerate(zip(windows, batch_scores, strict=True)):
        best_entail = max(best_entail, scores.entailment)
        best_contra = max(best_contra, scores.contradiction)
        scored_windows.append((idx, scores.entailment, window))

    # Early-stop when a window clearly entails without a competing contradiction.
    if best_entail >= thresholds.t_support and best_contra < thresholds.t_contradict:
        return best_entail, best_contra

    # One budgeted concatenated top-2-window pass for multi-sentence claims split across windows.
    if len(scored_windows) >= 2:
        top_two = sorted(scored_windows, key=lambda item: (-item[1], item[0]))[:2]
        top_two.sort(key=lambda item: item[0])
        trimmed_first, trimmed_second = _budget_pair_windows(
            top_two[0][2], top_two[1][2], claim_text
        )
        concatenated = f"{trimmed_first}\n\n{trimmed_second}"
        pair_scores = verifier.score_pair(concatenated, claim_text)
        best_entail = max(best_entail, pair_scores.entailment)
        best_contra = max(best_contra, pair_scores.contradiction)

    return best_entail, best_contra


def _find_conflicting_section_ids(
    supporting: list[RetrievedSection],
    contradicting: list[RetrievedSection],
) -> list[uuid.UUID]:
    conflicting: dict[uuid.UUID, None] = {}
    for sup_sec in supporting:
        for con_sec in contradicting:
            if sup_sec.section_id == con_sec.section_id:
                continue
            same_snapshot = sup_sec.snapshot_id == con_sec.snapshot_id
            cross_source_active = sup_sec.source_id != con_sec.source_id
            if same_snapshot or cross_source_active:
                conflicting.setdefault(sup_sec.section_id, None)
                conflicting.setdefault(con_sec.section_id, None)
    return list(conflicting.keys())


def verify_claim_against_sections(
    claim_text: str,
    claim_type: str,
    sections: list[RetrievedSection],
    verifier: NLIVerifier,
    thresholds: VerificationThresholds,
    *,
    check_symbols: bool | None = None,
) -> ClaimVerdict:
    """Verify a claim against all retrieved sections with windowing and conflict scoping."""
    if not sections:
        return ClaimVerdict(
            verdict="unsupported",
            best_entailment=0.0,
            best_contradiction=0.0,
            evidence_matches=[],
            conflicting_section_ids=[],
        )

    should_check_symbols = (
        claim_type in ("code_assertion", "verifiable_fact")
        if check_symbols is None
        else check_symbols
    )
    if should_check_symbols:
        section_texts = [
            f"{sec.title}\n{sec.content}".strip() if sec.title else sec.content
            for sec in sections
        ]
        symbol_result = verify_code_symbols(claim_text, section_texts)
        if not symbol_result.passed:
            return ClaimVerdict(
                verdict="unsupported",
                best_entailment=0.0,
                best_contradiction=0.0,
                evidence_matches=[],
                conflicting_section_ids=[],
            )

    best_entailment = 0.0
    best_contradiction = 0.0
    supporting_sections: list[RetrievedSection] = []
    contradicting_sections: list[RetrievedSection] = []
    evidence_matches: list[EvidenceMatch] = []

    for section in sections:
        sec_entail, sec_contra = _score_section(section, claim_text, verifier, thresholds)
        best_entailment = max(best_entailment, sec_entail)
        best_contradiction = max(best_contradiction, sec_contra)
        if sec_entail >= thresholds.t_support:
            supporting_sections.append(section)
            evidence_matches.append(
                EvidenceMatch(
                    section_id=section.section_id,
                    source_id=section.source_id,
                    section_key=section.section_key,
                    version_id=section.version_id,
                    nli_label="entailment",
                    score=sec_entail,
                )
            )
        if (
            sec_contra >= thresholds.t_contradict
            and sec_contra >= sec_entail + thresholds.contradiction_margin
        ):
            contradicting_sections.append(section)
            evidence_matches.append(
                EvidenceMatch(
                    section_id=section.section_id,
                    source_id=section.source_id,
                    section_key=section.section_key,
                    version_id=section.version_id,
                    nli_label="contradiction",
                    score=sec_contra,
                )
            )

    evidence_matches.sort(key=lambda match: (-match.score, str(match.section_id)))

    conflicting_ids = _find_conflicting_section_ids(supporting_sections, contradicting_sections)
    if conflicting_ids:
        return ClaimVerdict(
            verdict="conflicting",
            best_entailment=best_entailment,
            best_contradiction=best_contradiction,
            evidence_matches=evidence_matches,
            conflicting_section_ids=conflicting_ids,
        )

    # Use decisive contradicting_sections so cross-version v1-entail/v2-contra stays "contradicted"
    # while borderline same-section disagreements (below contradiction_margin) do not over-block.
    if contradicting_sections:
        verdict: VerdictLabel = "contradicted"
    elif best_entailment >= thresholds.t_support:
        verdict = "supported"
    elif best_entailment >= thresholds.t_uncertain:
        verdict = "uncertain"
    else:
        verdict = "unsupported"

    return ClaimVerdict(
        verdict=verdict,
        best_entailment=best_entailment,
        best_contradiction=best_contradiction,
        evidence_matches=evidence_matches,
        conflicting_section_ids=[],
    )
