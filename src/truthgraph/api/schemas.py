from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from truthgraph.connectors.wikipedia import validate_wikipedia_page_title

_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _strip_required(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be empty or whitespace")
    return cleaned


def _strip_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be empty or whitespace")
    return cleaned


class SourceCreateRequest(BaseModel):
    """Payload to register a versioned GitHub documentation or Wikipedia source."""

    model_config = ConfigDict(extra="forbid")

    connector_type: Literal["github_docs", "wikipedia"] = "github_docs"
    external_key: str = Field(min_length=1, max_length=256)
    display_name: str = Field(min_length=1, max_length=255)
    sync_interval_minutes: int = Field(default=60, ge=1, le=10080)
    config_json: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_external_key(self) -> SourceCreateRequest:
        if self.connector_type == "github_docs":
            cleaned = _strip_required(self.external_key)
            if len(cleaned) < 3 or len(cleaned) > 255 or not _GITHUB_REPO_RE.match(cleaned):
                raise ValueError("external_key must be in 'owner/repo' format")
            owner, repo = cleaned.split("/", 1)
            if owner in (".", "..") or repo in (".", ".."):
                raise ValueError("external_key must not use '.' or '..' path segments")
            self.external_key = cleaned
        else:
            self.external_key = validate_wikipedia_page_title(self.external_key)
        return self

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str) -> str:
        return _strip_required(value)


class SourceResponse(BaseModel):
    """Registered source with its latest snapshot version and impact status."""

    id: uuid.UUID
    connector_type: str
    external_key: str
    display_name: str
    sync_interval_minutes: int
    config_json: dict[str, Any]
    last_synced_at: datetime | None
    latest_snapshot_id: uuid.UUID | None = None
    latest_snapshot_version: str | None = None
    latest_impact_status: str | None = None


class SyncSourceRequest(BaseModel):
    """Optional parameters for triggering a manual source snapshot sync."""

    model_config = ConfigDict(extra="forbid")

    version_id: str | None = Field(default=None, max_length=255)

    @field_validator("version_id")
    @classmethod
    def _validate_version_id(cls, value: str | None) -> str | None:
        return _strip_optional(value)


class ImpactSummaryResponse(BaseModel):
    """Summary metrics produced by the change-impact engine after sync."""

    snapshot_id: uuid.UUID
    candidates_checked: int
    skipped_valid: int
    auto_repaired: int
    needs_review: int
    stale_drafts: int
    nli_calls: int
    llm_calls: int


class SyncSourceResponse(BaseModel):
    """Combined outcome of snapshot ingestion and triggered change-impact analysis."""

    source_id: uuid.UUID
    snapshot_id: uuid.UUID | None
    status: str
    diffs_created: int
    impact: ImpactSummaryResponse | None = None


class AskRequest(BaseModel):
    """Request body for grounded Q&A verification at t0."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    source_ids: list[uuid.UUID] | None = None
    as_of_version: str | None = Field(default=None, max_length=255)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        return _strip_required(value)

    @field_validator("as_of_version")
    @classmethod
    def _validate_as_of_version(cls, value: str | None) -> str | None:
        return _strip_optional(value)


class VerifyClaimsRequest(BaseModel):
    """Request body for verifying an external draft (stateless by default)."""

    model_config = ConfigDict(extra="forbid")

    draft_text: str = Field(min_length=1)
    source_ids: list[uuid.UUID] | None = None
    as_of_version: str | None = Field(default=None, max_length=255)
    track_for_drift: bool = False

    @field_validator("draft_text")
    @classmethod
    def _validate_draft_text(cls, value: str) -> str:
        return _strip_required(value)

    @field_validator("as_of_version")
    @classmethod
    def _validate_as_of_version(cls, value: str | None) -> str | None:
        return _strip_optional(value)


class EvidenceResponse(BaseModel):
    """Single source section backing or contradicting a verified claim."""

    section_id: uuid.UUID
    section_key: str
    section_title: str | None = None
    source_id: uuid.UUID
    source_external_key: str | None = None
    source_version: str | None = None
    relation: str
    nli_label: str
    nli_score: float
    verifier_model: str


class ClaimResponse(BaseModel):
    """Decomposed claim with verification verdict, score, and evidence provenance."""

    claim_index: int
    claim_text: str
    claim_type: str
    entities: list[str]
    verification_status: str
    nli_score: float | None
    evidence: list[EvidenceResponse]
    conflicting_section_ids: list[uuid.UUID] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    """Persisted verified or reviewed answer with claim-level provenance."""

    id: uuid.UUID
    artifact_type: str
    question: str | None
    temporal_intent: str
    as_of_version_id: str | None
    answer_text: str
    status: str
    is_auto_repaired: bool
    parent_answer_id: uuid.UUID | None
    suppressed_snapshot_id: uuid.UUID | None
    source_versions: list[str]
    claims: list[ClaimResponse]
    created_at: datetime
    updated_at: datetime


class VerifyClaimsResponse(BaseModel):
    """Outcome for stateless or opt-in tracked draft claim verification."""

    status: str
    answer_text: str
    temporal_intent: str
    as_of_version_id: str | None
    is_auto_repaired: bool
    answer_id: uuid.UUID | None = None
    error_message: str | None = None
    source_versions: list[str]
    claims: list[ClaimResponse]


class ConflictingSectionResponse(BaseModel):
    """Source section involved in a failed candidate repair or conflict."""

    section_id: uuid.UUID
    section_key: str
    title: str
    content: str
    source_id: uuid.UUID
    source_external_key: str | None = None
    version_id: str | None = None


class DriftInboxItem(BaseModel):
    """Drift inbox entry annotated for side-by-side comparison and human review."""

    answer_id: uuid.UUID
    artifact_type: str
    question: str | None
    status: str
    temporal_intent: str
    as_of_version_id: str | None
    old_answer_text: str
    repaired_answer_id: uuid.UUID | None = None
    repaired_answer_text: str | None = None
    repaired_answer_status: str | None = None
    is_auto_repaired: bool = False
    candidate_text: str | None = None
    candidate_failure_reason: str | None = None
    trigger_type: str | None = None
    reason: str | None = None
    snapshot_id: uuid.UUID | None = None
    snapshot_version: str | None = None
    source_id: uuid.UUID | None = None
    source_external_key: str | None = None
    conflicting_sections: list[ConflictingSectionResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class DriftInboxResponse(BaseModel):
    """Filtered drift inbox items alongside status summary counts."""

    total: int
    counts_by_status: dict[str, int]
    items: list[DriftInboxItem]


class SyncRunResponse(BaseModel):
    """Single ingestion or impact pipeline run record."""

    id: uuid.UUID
    source_id: uuid.UUID
    source_external_key: str | None = None
    snapshot_id: uuid.UUID | None = None
    snapshot_version: str | None = None
    stage: str
    status: str
    sections_diffed: int
    candidates_found: int
    nli_calls: int
    llm_calls: int
    duration_ms: int
    error_message: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class SyncHealthResponse(BaseModel):
    """Overall database and sync/impact pipeline health summary."""

    status: Literal["ok", "degraded"]
    db_ok: bool
    sources_count: int
    snapshots_count: int
    total_runs: int
    failed_runs: int
    recent_runs: list[SyncRunResponse]
