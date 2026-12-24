from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from truthgraph.ml.nli import NLIVerifier, window_text
from truthgraph.retrieval.hybrid import RetrievedSection
from truthgraph.verification.symbols import verify_code_symbols

VerdictLabel = Literal["supported", "contradicted", "uncertain", "unsupported", "conflicting"]


@dataclass(frozen=True, slots=True)
class VerificationThresholds:
    """Three-zone NLI probability cutoffs for claim verification."""

    t_support: float = 0.70
    t_contradict: float = 0.70
    t_uncertain: float = 0.45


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


def _score_section(
    section: RetrievedSection,
    claim_text: str,
    verifier: NLIVerifier,
    thresholds: VerificationThresholds,
) -> tuple[float, float]:
    full_text = (
        f"{section.title}\n\n{section.content}".strip() if section.title else section.content
    )
    windows = window_text(full_text, window_tokens=300, overlap_tokens=60)
    if not windows:
        return 0.0, 0.0

    scored_windows: list[tuple[int, float, str]] = []
    best_entail = 0.0
    best_contra = 0.0
    for idx, window in enumerate(windows):
        scores = verifier.score_pair(window, claim_text)
        best_entail = max(best_entail, scores.entailment)
        best_contra = max(best_contra, scores.contradiction)
        scored_windows.append((idx, scores.entailment, window))

    # One concatenated top-2-window pass for multi-sentence claims split across windows.
    if best_entail < thresholds.t_support and len(scored_windows) >= 2:
        top_two = sorted(scored_windows, key=lambda item: (-item[1], item[0]))[:2]
        top_two.sort(key=lambda item: item[0])
        concatenated = "\n\n".join(item[2] for item in top_two)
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

    if claim_type == "code_assertion":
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
        if sec_contra >= thresholds.t_contradict:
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

    if best_contradiction >= thresholds.t_contradict:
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
