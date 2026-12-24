from __future__ import annotations

import logging
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from truthgraph.api.app import AppDependencies
from truthgraph.api.routes import query_drift_inbox, serialize_answer, serialize_draft_result
from truthgraph.db.models import Source
from truthgraph.llm.client import LLMClient
from truthgraph.ml.embeddings import EmbeddingProvider
from truthgraph.ml.nli import NLIVerifier
from truthgraph.verification.qa_service import _get_verifier_model, verify_draft_claims
from truthgraph.verification.qa_service import ask_verified as run_ask_verified

logger = logging.getLogger(__name__)

StaleFilterStatus = Literal[
    "needs_review",
    "stale",
    "superseded",
    "verified_override",
    "archived",
]


def _clean_required(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be empty or whitespace")
    return cleaned


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be empty or whitespace")
    return cleaned


def _clean_source_filter(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    cleaned: list[str] = []
    for entry in value:
        item = entry.strip()
        if not item:
            raise ValueError("source_filter entries must not be empty or whitespace")
        cleaned.append(item)
    return cleaned


class AskVerifiedArgs(BaseModel):
    """Validated input model for the `ask_verified` MCP tool."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    source_filter: list[str] | None = None
    as_of_version: str | None = Field(default=None, max_length=255)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        return _clean_required(value)

    @field_validator("source_filter")
    @classmethod
    def _validate_source_filter(cls, value: list[str] | None) -> list[str] | None:
        return _clean_source_filter(value)

    @field_validator("as_of_version")
    @classmethod
    def _validate_as_of_version(cls, value: str | None) -> str | None:
        return _clean_optional(value)


class VerifyClaimsArgs(BaseModel):
    """Validated input model for the `verify_claims` MCP tool."""

    model_config = ConfigDict(extra="forbid")

    draft_text: str = Field(min_length=1)
    source_filter: list[str] | None = None
    track_for_drift: bool = False

    @field_validator("draft_text")
    @classmethod
    def _validate_draft_text(cls, value: str) -> str:
        return _clean_required(value)

    @field_validator("source_filter")
    @classmethod
    def _validate_source_filter(cls, value: list[str] | None) -> list[str] | None:
        return _clean_source_filter(value)


class ListStaleAnswersArgs(BaseModel):
    """Validated input model for the strictly read-only `list_stale_answers` MCP tool."""

    model_config = ConfigDict(extra="forbid")

    source_id: str | None = Field(default=None, max_length=255)
    status: StaleFilterStatus | None = None

    @field_validator("source_id")
    @classmethod
    def _validate_source_id(cls, value: str | None) -> str | None:
        return _clean_optional(value)


@contextmanager
def readonly_session(
    session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    """Yield a database session enforced as read-only at the engine/transaction layer."""
    session = session_factory()
    dialect_name = session.get_bind().dialect.name
    sqlite_guarded = False
    try:
        if dialect_name == "sqlite":
            session.execute(text("PRAGMA query_only = ON"))
            sqlite_guarded = True
        elif dialect_name == "postgresql":
            session.execute(text("SET TRANSACTION READ ONLY"))
        yield session
    finally:
        try:
            session.rollback()
        finally:
            if sqlite_guarded:
                try:
                    session.execute(text("PRAGMA query_only = OFF"))
                except Exception:
                    logger.warning("Failed to restore SQLite PRAGMA query_only = OFF")
            session.close()


def _resolve_single_source_id(session: Session, identifier: str) -> uuid.UUID:
    parsed_uuid: uuid.UUID | None = None
    try:
        parsed_uuid = uuid.UUID(identifier)
    except ValueError:
        parsed_uuid = None

    if parsed_uuid is not None:
        found = session.scalars(select(Source.id).where(Source.id == parsed_uuid)).first()
        if found is not None:
            return found

    by_key = session.scalars(select(Source.id).where(Source.external_key == identifier)).first()
    if by_key is not None:
        return by_key
    raise ValueError(f"Unknown source filter: {identifier!r}")


def _resolve_source_ids(
    session: Session, source_filter: list[str] | None
) -> list[uuid.UUID] | None:
    if source_filter is None:
        return None
    if not source_filter:
        return []
    return [_resolve_single_source_id(session, entry) for entry in source_filter]


def create_mcp_server(
    *,
    session_factory: sessionmaker[Session] | None = None,
    llm_client: LLMClient | None = None,
    embedder: EmbeddingProvider | None = None,
    verifier: NLIVerifier | None = None,
) -> MCPServer:
    """Create the thin 3-tool TRUTHGRAPH stdio MCP server with injectable deps."""
    deps = AppDependencies(
        session_factory=session_factory,
        llm_client=llm_client,
        embedder=embedder,
        verifier=verifier,
    )
    server = MCPServer(
        name="truthgraph",
        version="0.1.0",
        instructions=(
            "Use TRUTHGRAPH to ground answers in versioned documentation, verify draft claims "
            "without mutating state by default, and inspect stale or needs-review answers."
        ),
    )

    @server.tool(
        name="ask_verified",
        description=(
            "Answer a question grounded in indexed documentation with claim-level NLI "
            "verification, grounding scores, and cited source versions."
        ),
    )
    def ask_verified(
        question: Annotated[str, Field(min_length=1, description="Question to answer.")],
        source_filter: Annotated[
            list[str] | None,
            Field(
                default=None,
                description="Optional source UUIDs or external_keys (e.g. 'pydantic/pydantic').",
            ),
        ] = None,
        as_of_version: Annotated[
            str | None,
            Field(
                default=None,
                description="Optional release tag to pin verification to a historical version.",
            ),
        ] = None,
    ) -> dict[str, Any]:
        try:
            args = AskVerifiedArgs(
                question=question,
                source_filter=source_filter,
                as_of_version=as_of_version,
            )
            with deps.resolve_session_factory()() as session:
                source_ids = _resolve_source_ids(session, args.source_filter)
                answer = run_ask_verified(
                    session,
                    args.question,
                    deps.resolve_llm(),
                    deps.resolve_embedder(),
                    deps.resolve_verifier(),
                    source_ids=source_ids,
                    as_of_version=args.as_of_version,
                )
                serialized = serialize_answer(session, answer)
        except (ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        return serialized.model_dump(mode="json")

    @server.tool(
        name="verify_claims",
        description=(
            "Decompose and verify factual/code claims in a draft against indexed documentation. "
            "Stateless one-shot check by default; set track_for_drift=true to persist for alerts."
        ),
    )
    def verify_claims(
        draft_text: Annotated[str, Field(min_length=1, description="Draft text to fact-check.")],
        source_filter: Annotated[
            list[str] | None,
            Field(
                default=None,
                description="Optional source UUIDs or external_keys (e.g. 'fastapi/fastapi').",
            ),
        ] = None,
        track_for_drift: Annotated[
            bool,
            Field(
                default=False,
                description="When true, persist this draft for future drift alerts only.",
            ),
        ] = False,
    ) -> dict[str, Any]:
        try:
            args = VerifyClaimsArgs(
                draft_text=draft_text,
                source_filter=source_filter,
                track_for_drift=track_for_drift,
            )
            with deps.resolve_session_factory()() as session:
                source_ids = _resolve_source_ids(session, args.source_filter)
                verifier = deps.resolve_verifier()
                result = verify_draft_claims(
                    session,
                    args.draft_text,
                    deps.resolve_llm(),
                    deps.resolve_embedder(),
                    verifier,
                    source_ids=source_ids,
                    track_for_drift=args.track_for_drift,
                )
                serialized = serialize_draft_result(
                    session,
                    result,
                    verifier_model=_get_verifier_model(verifier),
                )
        except (ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        return serialized.model_dump(mode="json")

    @server.tool(
        name="list_stale_answers",
        description=(
            "Strictly read-only query returning recently invalidated, auto-repaired, stale, "
            "or needs_review answers and drafts with diff reasons."
        ),
        annotations=ToolAnnotations(
            title="List Stale Answers",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    def list_stale_answers(
        source_id: Annotated[
            str | None,
            Field(
                default=None,
                description="Optional source UUID or external_key to filter drift items.",
            ),
        ] = None,
        status: Annotated[
            StaleFilterStatus | None,
            Field(
                default=None,
                description=(
                    "Optional status filter: needs_review, stale, superseded, "
                    "verified_override, or archived."
                ),
            ),
        ] = None,
    ) -> dict[str, Any]:
        try:
            args = ListStaleAnswersArgs(source_id=source_id, status=status)
            with readonly_session(deps.resolve_session_factory()) as session:
                resolved_source_id = (
                    _resolve_single_source_id(session, args.source_id)
                    if args.source_id is not None
                    else None
                )
                inbox = query_drift_inbox(
                    session,
                    source_id=resolved_source_id,
                    status_filter=args.status,
                )
        except (ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        return inbox.model_dump(mode="json")

    return server


mcp = create_mcp_server()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
