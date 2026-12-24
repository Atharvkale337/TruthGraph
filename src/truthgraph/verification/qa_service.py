from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from truthgraph.config import get_settings
from truthgraph.db.models import EMBEDDING_DIM, Answer, Claim, ClaimEvidence
from truthgraph.domain.state_machine import AnswerStatus
from truthgraph.llm.client import LLMClient
from truthgraph.ml.embeddings import EmbeddingProvider
from truthgraph.ml.nli import NLIVerifier
from truthgraph.retrieval.hybrid import RetrievedSection, retrieve_sections
from truthgraph.verification.gate import (
    ClaimVerdict,
    EvidenceMatch,
    VerdictLabel,
    VerificationThresholds,
    verify_claim_against_sections,
)
from truthgraph.verification.prompts import (
    ClaimRevision,
    DecomposedClaim,
    DraftAnswerPayload,
    RepairAnswerPayload,
    build_draft_verification_prompt,
    build_qa_prompt,
    build_repair_prompt,
)

logger = logging.getLogger(__name__)

_REPAIRABLE_VERDICTS: frozenset[str] = frozenset({"unsupported", "contradicted"})
_INSUFFICIENT_DOCS_MESSAGE = "Insufficient verified source documentation to answer this question."


@dataclass(frozen=True, slots=True)
class VerifiedClaimResult:
    """Verification outcome for a single decomposed claim."""

    claim_index: int
    claim_text: str
    claim_type: str
    entities: list[str]
    verification_status: VerdictLabel | Literal["non_verifiable"]
    nli_score: float | None
    evidence_matches: list[EvidenceMatch]
    conflicting_section_ids: list[uuid.UUID]


@dataclass(frozen=True, slots=True)
class DraftVerificationResult:
    """Outcome returned by `verify_draft_claims()` (stateless unless `track_for_drift=True`)."""

    status: AnswerStatus
    answer_text: str
    temporal_intent: str
    as_of_version_id: str | None
    claims: list[VerifiedClaimResult]
    is_auto_repaired: bool
    answer_id: uuid.UUID | None = None
    error_message: str | None = None


def _resolve_thresholds(thresholds: VerificationThresholds | None) -> VerificationThresholds:
    if thresholds is not None:
        return thresholds
    settings = get_settings()
    return VerificationThresholds(
        t_support=settings.t_support,
        t_contradict=settings.t_contradict,
        t_uncertain=settings.t_uncertain,
    )


def _format_thresholds_version(thresholds: VerificationThresholds) -> str:
    return (
        f"v1:s={thresholds.t_support:.2f},"
        f"c={thresholds.t_contradict:.2f},"
        f"u={thresholds.t_uncertain:.2f}"
    )


def _get_verifier_model(verifier: NLIVerifier) -> str:
    name = getattr(verifier, "model_name", None) or type(verifier).__name__
    return str(name)[:255]


def _apply_repair_revisions(
    claim_pairs: list[tuple[DecomposedClaim, ClaimVerdict | None]],
    failing_indices: set[int],
    revisions: list[ClaimRevision],
    sections: list[RetrievedSection],
    verifier: NLIVerifier,
    thresholds: VerificationThresholds,
) -> tuple[list[tuple[DecomposedClaim, ClaimVerdict | None]], bool]:
    """Merge repair revisions ONLY into failing Pass 1 slots; lock all other claims verbatim."""
    revisions_by_index: dict[int, ClaimRevision] = {}
    for revision in revisions:
        if revision.claim_index not in failing_indices:
            logger.warning(
                "Ignoring out-of-scope repair revision for non-flagged claim_index=%d",
                revision.claim_index,
            )
            continue
        if revision.claim_index in revisions_by_index:
            raise ValueError(f"Duplicate repair revision for claim_index={revision.claim_index}")
        revisions_by_index[revision.claim_index] = revision

    merged: list[tuple[DecomposedClaim, ClaimVerdict | None]] = []
    for idx, (orig_claim, orig_verdict) in enumerate(claim_pairs):
        if idx not in failing_indices or idx not in revisions_by_index:
            merged.append((orig_claim, orig_verdict))
            continue

        revision = revisions_by_index[idx]
        if revision.action == "remove":
            continue

        if revision.claim_text is None or not revision.claim_text.strip():
            raise ValueError(f"Empty replacement claim_text for claim_index={idx}")
        new_claim_type = (
            revision.claim_type if revision.claim_type is not None else orig_claim.claim_type
        )
        new_claim = DecomposedClaim(
            claim_text=revision.claim_text.strip(),
            claim_type=new_claim_type,
            entities=list(revision.entities),
        )
        new_verdict = verify_claim_against_sections(
            new_claim.claim_text,
            new_claim.claim_type,
            sections,
            verifier,
            thresholds,
        )
        merged.append((new_claim, new_verdict))
    return merged, bool(revisions_by_index)


def _verify_claims(
    claims: list[DecomposedClaim],
    sections: list[RetrievedSection],
    verifier: NLIVerifier,
    thresholds: VerificationThresholds,
) -> list[tuple[DecomposedClaim, ClaimVerdict | None]]:
    results: list[tuple[DecomposedClaim, ClaimVerdict | None]] = []
    for claim in claims:
        if claim.claim_type == "non_verifiable":
            results.append((claim, None))
            continue
        verdict = verify_claim_against_sections(
            claim.claim_text,
            claim.claim_type,
            sections,
            verifier,
            thresholds,
        )
        results.append((claim, verdict))
    return results


def _determine_answer_status(
    has_sections: bool,
    claim_pairs: list[tuple[DecomposedClaim, ClaimVerdict | None]],
) -> AnswerStatus:
    if not has_sections or not claim_pairs:
        return AnswerStatus.BLOCKED

    verifiable = [verdict for claim, verdict in claim_pairs if claim.claim_type != "non_verifiable"]
    if not verifiable:
        return AnswerStatus.BLOCKED

    supported_count = sum(1 for v in verifiable if v is not None and v.verdict == "supported")
    review_count = sum(
        1 for v in verifiable if v is not None and v.verdict in ("conflicting", "uncertain")
    )

    if supported_count == len(verifiable):
        return AnswerStatus.VERIFIED
    if review_count > 0 or supported_count > 0:
        return AnswerStatus.NEEDS_REVIEW
    return AnswerStatus.BLOCKED


def _claim_nli_score(verdict: ClaimVerdict | None) -> float | None:
    if verdict is None:
        return None
    if verdict.verdict in ("contradicted", "conflicting"):
        return verdict.best_contradiction
    return verdict.best_entailment


def _to_verified_claim_results(
    claim_pairs: list[tuple[DecomposedClaim, ClaimVerdict | None]],
) -> list[VerifiedClaimResult]:
    results: list[VerifiedClaimResult] = []
    for idx, (claim, verdict) in enumerate(claim_pairs):
        if verdict is None:
            results.append(
                VerifiedClaimResult(
                    claim_index=idx,
                    claim_text=claim.claim_text,
                    claim_type=claim.claim_type,
                    entities=list(claim.entities),
                    verification_status="non_verifiable",
                    nli_score=None,
                    evidence_matches=[],
                    conflicting_section_ids=[],
                )
            )
            continue
        supported_matches = (
            [m for m in verdict.evidence_matches if m.nli_label == "entailment"]
            if verdict.verdict == "supported"
            else list(verdict.evidence_matches)
        )
        results.append(
            VerifiedClaimResult(
                claim_index=idx,
                claim_text=claim.claim_text,
                claim_type=claim.claim_type,
                entities=list(claim.entities),
                verification_status=verdict.verdict,
                nli_score=_claim_nli_score(verdict),
                evidence_matches=supported_matches,
                conflicting_section_ids=list(verdict.conflicting_section_ids),
            )
        )
    return results


def _embed_verifiable_claims(
    claim_pairs: list[tuple[DecomposedClaim, ClaimVerdict | None]],
    embedder: EmbeddingProvider,
) -> list[list[float] | None]:
    verifiable_indices: list[int] = []
    texts: list[str] = []
    for idx, (claim, _verdict) in enumerate(claim_pairs):
        if claim.claim_type != "non_verifiable":
            verifiable_indices.append(idx)
            texts.append(claim.claim_text)

    embeddings: list[list[float] | None] = [None] * len(claim_pairs)
    if not texts:
        return embeddings

    vectors = embedder.embed_texts(texts)
    if len(vectors) != len(texts):
        raise ValueError(f"Embedder returned {len(vectors)} vectors for {len(texts)} claims")
    for idx, vec in zip(verifiable_indices, vectors, strict=True):
        if len(vec) != EMBEDDING_DIM:
            raise ValueError(f"Expected {EMBEDDING_DIM}-dim claim embedding, got {len(vec)}")
        embeddings[idx] = [float(x) for x in vec]
    return embeddings


def _persist_answer(
    session: Session,
    *,
    artifact_type: Literal["qa", "external_draft"],
    question: str | None,
    temporal_intent: str,
    as_of_version_id: str | None,
    answer_text: str,
    status: AnswerStatus,
    is_auto_repaired: bool,
    claim_pairs: list[tuple[DecomposedClaim, ClaimVerdict | None]],
    claim_embeddings: list[list[float] | None],
    verifier_model: str,
    thresholds_version: str,
) -> Answer:
    answer = Answer(
        artifact_type=artifact_type,
        question=question,
        temporal_intent=temporal_intent,
        as_of_version_id=as_of_version_id,
        answer_text=answer_text,
        status=status.value,
        is_auto_repaired=is_auto_repaired,
    )
    session.add(answer)
    session.flush()

    for idx, ((claim, verdict), embedding) in enumerate(
        zip(claim_pairs, claim_embeddings, strict=True)
    ):
        claim_status = "non_verifiable" if verdict is None else verdict.verdict
        claim_row = Claim(
            answer_id=answer.id,
            claim_index=idx,
            claim_type=claim.claim_type,
            claim_text=claim.claim_text,
            embedding=embedding,
            entities=list(claim.entities),
            verification_status=claim_status,
            nli_score=_claim_nli_score(verdict),
            verifier_model=verifier_model,
            thresholds_version=thresholds_version,
        )
        session.add(claim_row)
        session.flush()

        # Defense in depth: only persist ClaimEvidence for supported claims on non-blocked answers.
        if (
            status != AnswerStatus.BLOCKED
            and claim.claim_type != "non_verifiable"
            and verdict is not None
            and verdict.verdict == "supported"
        ):
            for match in verdict.evidence_matches:
                if match.nli_label != "entailment":
                    continue
                session.add(
                    ClaimEvidence(
                        claim_id=claim_row.id,
                        section_id=match.section_id,
                        section_key=match.section_key,
                        source_id=match.source_id,
                        relation="verified_support",
                        nli_label=match.nli_label,
                        nli_score=match.score,
                        verifier_model=verifier_model,
                    )
                )

    session.commit()
    return answer


def _persist_blocked_answer(
    session: Session,
    *,
    artifact_type: Literal["qa", "external_draft"],
    question: str | None,
    as_of_version: str | None,
    answer_text: str,
    verifier_model: str,
    thresholds_version: str,
) -> Answer:
    return _persist_answer(
        session,
        artifact_type=artifact_type,
        question=question,
        temporal_intent="as_of_version" if as_of_version is not None else "current_state",
        as_of_version_id=as_of_version,
        answer_text=answer_text,
        status=AnswerStatus.BLOCKED,
        is_auto_repaired=False,
        claim_pairs=[],
        claim_embeddings=[],
        verifier_model=verifier_model,
        thresholds_version=thresholds_version,
    )


def ask_verified(
    session: Session,
    question: str,
    llm: LLMClient,
    embedder: EmbeddingProvider,
    verifier: NLIVerifier,
    source_ids: list[uuid.UUID] | None = None,
    as_of_version: str | None = None,
    *,
    thresholds: VerificationThresholds | None = None,
    top_k: int = 6,
) -> Answer:
    """Answer a question with fail-closed t0 verification, 1-pass repair, and provenance."""
    active_thresholds = _resolve_thresholds(thresholds)
    thresholds_version = _format_thresholds_version(active_thresholds)
    verifier_model = _get_verifier_model(verifier)

    def _block(answer_text: str) -> Answer:
        return _persist_blocked_answer(
            session,
            artifact_type="qa",
            question=question,
            as_of_version=as_of_version,
            answer_text=answer_text,
            verifier_model=verifier_model,
            thresholds_version=thresholds_version,
        )

    try:
        sections = retrieve_sections(
            session,
            question,
            embedder,
            source_ids=source_ids,
            as_of_version=as_of_version,
            top_k=top_k,
        )
    except SQLAlchemyError:
        raise
    except Exception as exc:
        logger.warning("ask_verified failed closed on retrieval (%s)", type(exc).__name__)
        return _block(f"Answer blocked due to retrieval failure ({type(exc).__name__}).")
    if not sections:
        return _block(_INSUFFICIENT_DOCS_MESSAGE)

    system_prompt, user_prompt = build_qa_prompt(
        question,
        sections,
        as_of_version=as_of_version,
    )
    try:
        payload, _meta = llm.generate_json(system_prompt, user_prompt, DraftAnswerPayload)
    except Exception as exc:
        logger.warning("ask_verified failed closed on LLM generation (%s)", type(exc).__name__)
        return _block(f"Answer blocked due to verification failure ({type(exc).__name__}).")

    if not payload.claims:
        return _block("Answer blocked because no verifiable claims were decomposed.")

    try:
        claim_pairs = _verify_claims(payload.claims, sections, verifier, active_thresholds)
    except Exception as exc:
        logger.warning("ask_verified failed closed on NLI verification (%s)", type(exc).__name__)
        return _block(f"Answer blocked due to verification failure ({type(exc).__name__}).")

    failing_for_repair: list[tuple[int, DecomposedClaim, str]] = [
        (idx, claim, verdict.verdict)
        for idx, (claim, verdict) in enumerate(claim_pairs)
        if claim.claim_type != "non_verifiable"
        and verdict is not None
        and verdict.verdict in _REPAIRABLE_VERDICTS
    ]

    is_auto_repaired = False
    answer_text = payload.answer_text
    if failing_for_repair:
        failing_indices = {idx for idx, _claim, _verdict_label in failing_for_repair}
        repair_system, repair_user = build_repair_prompt(
            question,
            payload,
            failing_for_repair,
            sections,
            as_of_version=as_of_version,
        )
        try:
            repaired_payload, _repair_meta = llm.generate_json(
                repair_system,
                repair_user,
                RepairAnswerPayload,
            )
        except Exception as exc:
            logger.warning("ask_verified failed closed on repair LLM call (%s)", type(exc).__name__)
            return _block(f"Answer blocked due to repair failure ({type(exc).__name__}).")

        try:
            claim_pairs, applied_any = _apply_repair_revisions(
                claim_pairs,
                failing_indices,
                repaired_payload.revisions,
                sections,
                verifier,
                active_thresholds,
            )
        except Exception as exc:
            logger.warning(
                "ask_verified failed closed on repair merge/verification (%s)", type(exc).__name__
            )
            return _block(f"Answer blocked due to verification failure ({type(exc).__name__}).")
        if applied_any:
            answer_text = repaired_payload.answer_text
            is_auto_repaired = True
        else:
            logger.warning(
                "ask_verified ignored repair answer_text because no in-scope revisions were applied"
            )

    status = _determine_answer_status(bool(sections), claim_pairs)
    try:
        claim_embeddings = _embed_verifiable_claims(claim_pairs, embedder)
    except Exception as exc:
        logger.warning("ask_verified failed closed on claim embedding (%s)", type(exc).__name__)
        return _block(f"Answer blocked due to embedding failure ({type(exc).__name__}).")

    effective_version = as_of_version if as_of_version is not None else payload.as_of_version_id
    effective_intent = "as_of_version" if as_of_version is not None else payload.temporal_intent
    return _persist_answer(
        session,
        artifact_type="qa",
        question=question,
        temporal_intent=effective_intent,
        as_of_version_id=effective_version,
        answer_text=answer_text,
        status=status,
        is_auto_repaired=is_auto_repaired,
        claim_pairs=claim_pairs,
        claim_embeddings=claim_embeddings,
        verifier_model=verifier_model,
        thresholds_version=thresholds_version,
    )


def verify_draft_claims(
    session: Session,
    draft_text: str,
    llm: LLMClient,
    embedder: EmbeddingProvider,
    verifier: NLIVerifier,
    source_ids: list[uuid.UUID] | None = None,
    track_for_drift: bool = False,
    *,
    as_of_version: str | None = None,
    thresholds: VerificationThresholds | None = None,
    top_k: int = 6,
) -> DraftVerificationResult:
    """Verify an external draft statelessly, or persist it for drift tracking when opted in."""
    active_thresholds = _resolve_thresholds(thresholds)
    thresholds_version = _format_thresholds_version(active_thresholds)
    verifier_model = _get_verifier_model(verifier)
    default_intent = "as_of_version" if as_of_version is not None else "current_state"

    def _fail_closed(error_message: str) -> DraftVerificationResult:
        answer_id: uuid.UUID | None = None
        if track_for_drift:
            blocked = _persist_blocked_answer(
                session,
                artifact_type="external_draft",
                question=None,
                as_of_version=as_of_version,
                answer_text=draft_text,
                verifier_model=verifier_model,
                thresholds_version=thresholds_version,
            )
            answer_id = blocked.id
        return DraftVerificationResult(
            status=AnswerStatus.BLOCKED,
            answer_text=draft_text,
            temporal_intent=default_intent,
            as_of_version_id=as_of_version,
            claims=[],
            is_auto_repaired=False,
            answer_id=answer_id,
            error_message=error_message,
        )

    try:
        sections = retrieve_sections(
            session,
            draft_text,
            embedder,
            source_ids=source_ids,
            as_of_version=as_of_version,
            top_k=top_k,
        )
    except SQLAlchemyError:
        raise
    except Exception as exc:
        logger.warning("verify_draft_claims failed closed on retrieval (%s)", type(exc).__name__)
        return _fail_closed(f"Retrieval failed ({type(exc).__name__})")
    if not sections:
        return _fail_closed(_INSUFFICIENT_DOCS_MESSAGE)

    system_prompt, user_prompt = build_draft_verification_prompt(draft_text, sections)
    try:
        payload, _meta = llm.generate_json(system_prompt, user_prompt, DraftAnswerPayload)
    except Exception as exc:
        logger.warning("verify_draft_claims failed closed on LLM call (%s)", type(exc).__name__)
        return _fail_closed(f"LLM generation failed ({type(exc).__name__})")

    if not payload.claims:
        return _fail_closed("No verifiable claims were decomposed from draft")

    try:
        claim_pairs = _verify_claims(payload.claims, sections, verifier, active_thresholds)
    except Exception as exc:
        logger.warning("verify_draft_claims failed closed on NLI check (%s)", type(exc).__name__)
        return _fail_closed(f"NLI verification failed ({type(exc).__name__})")

    status = _determine_answer_status(bool(sections), claim_pairs)
    effective_version = as_of_version if as_of_version is not None else payload.as_of_version_id
    effective_intent = "as_of_version" if as_of_version is not None else payload.temporal_intent
    claim_results = _to_verified_claim_results(claim_pairs)

    answer_id: uuid.UUID | None = None
    if track_for_drift:
        try:
            claim_embeddings = _embed_verifiable_claims(claim_pairs, embedder)
        except Exception as exc:
            logger.warning(
                "verify_draft_claims failed closed on claim embedding (%s)", type(exc).__name__
            )
            return _fail_closed(f"Claim embedding failed ({type(exc).__name__})")
        persisted = _persist_answer(
            session,
            artifact_type="external_draft",
            question=None,
            temporal_intent=effective_intent,
            as_of_version_id=effective_version,
            answer_text=draft_text,
            status=status,
            is_auto_repaired=False,
            claim_pairs=claim_pairs,
            claim_embeddings=claim_embeddings,
            verifier_model=verifier_model,
            thresholds_version=thresholds_version,
        )
        answer_id = persisted.id

    return DraftVerificationResult(
        status=status,
        answer_text=draft_text,
        temporal_intent=effective_intent,
        as_of_version_id=effective_version,
        claims=claim_results,
        is_auto_repaired=False,
        answer_id=answer_id,
    )
