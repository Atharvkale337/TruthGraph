from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from truthgraph.connectors.base import NormalizedSection, SnapshotPayload
from truthgraph.db.models import (
    Answer,
    CandidateRepair,
    Claim,
    ClaimEvidence,
    InvalidationEvent,
    Section,
    Snapshot,
    Source,
    SyncRun,
)
from truthgraph.db.session import Base
from truthgraph.llm.client import FakeLLMClient, LLMError
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider
from truthgraph.ml.nli import MockNLIVerifier, NLIScores
from truthgraph.verification.prompts import DecomposedClaim, DraftAnswerPayload


def _make_sqlite_session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class _ScriptedConnector:
    def __init__(
        self,
        external_key: str,
        snapshots: dict[str, tuple[datetime, list[NormalizedSection]]],
        *,
        fail_with: Exception | None = None,
    ) -> None:
        self.external_key = external_key
        self._snapshots = snapshots
        self._fail_with = fail_with
        self.closed = False

    def fetch_snapshot(self, version_id: str | None = None) -> SnapshotPayload:
        if self._fail_with is not None:
            raise self._fail_with
        key = version_id if version_id is not None else next(reversed(self._snapshots))
        published_at, sections = self._snapshots[key]
        return SnapshotPayload(
            external_key=self.external_key,
            version_id=key,
            published_at=published_at,
            sections=list(sections),
            metadata={"release_url": f"https://github.com/{self.external_key}/releases/tag/{key}"},
        )

    def close(self) -> None:
        self.closed = True


_V1_CLAIM = (
    "Use `AuthClient.create_token(ttl=3600)` to issue access tokens valid for 3600 seconds."
)
_V2_CLAIM = (
    "Use `AuthClient.issue_token(ttl=1800)` to issue access tokens valid for 1800 seconds."
)


def _sample_v1_sections() -> list[NormalizedSection]:
    return [
        NormalizedSection(
            section_key="docs/auth.md#oauth-tokens",
            title="OAuth Tokens",
            content=_V1_CLAIM,
            url="https://github.com/acme/docs/blob/v1.0.0/docs/auth.md#oauth-tokens",
        )
    ]


def _sample_v2_sections_changed() -> list[NormalizedSection]:
    return [
        NormalizedSection(
            section_key="docs/auth.md#oauth-tokens",
            title="OAuth Tokens",
            content=_V2_CLAIM,
            url="https://github.com/acme/docs/blob/v2.0.0/docs/auth.md#oauth-tokens",
        )
    ]


def _parse_mcp_json(result: Any) -> dict[str, Any]:
    assert not result.is_error
    assert result.content
    return json.loads(result.content[0].text)


def test_cors_and_source_registration_and_listing(tmp_path: Path) -> None:
    from truthgraph.api.app import create_app

    sf = _make_sqlite_session_factory()
    app = create_app(
        session_factory=sf,
        llm_client=FakeLLMClient(),
        embedder=HashFakeEmbeddingProvider(),
        verifier=MockNLIVerifier(),
        benchmark_results_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    preflight = client.options(
        "/api/sources",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

    disallowed = client.options(
        "/api/sources",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None

    bad_type = client.post(
        "/api/sources",
        json={
            "connector_type": "confluence",
            "external_key": "acme/docs",
            "display_name": "Acme Docs",
        },
    )
    assert bad_type.status_code == 422

    bad_key = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "not-a-valid-repo-key",
            "display_name": "Acme Docs",
        },
    )
    assert bad_key.status_code == 422

    bad_key_extra_slash = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/docs/extra",
            "display_name": "Acme Docs",
        },
    )
    assert bad_key_extra_slash.status_code == 422

    created = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/docs",
            "display_name": "Acme Docs",
            "sync_interval_minutes": 30,
            "config_json": {"docs_path": "docs"},
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["external_key"] == "acme/docs"
    assert body["display_name"] == "Acme Docs"
    assert body["sync_interval_minutes"] == 30
    assert body["latest_snapshot_version"] is None
    assert body["latest_impact_status"] is None

    dup = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/docs",
            "display_name": "Acme Docs Duplicate",
        },
    )
    assert dup.status_code == 409

    listed = client.get("/api/sources")
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["id"] == body["id"]


def test_sync_ask_verify_claims_and_drift_inbox_flow(tmp_path: Path) -> None:
    from truthgraph.api.app import create_app

    sf = _make_sqlite_session_factory()
    embedder = HashFakeEmbeddingProvider()
    verifier = MockNLIVerifier()
    llm = FakeLLMClient(
        responses=[
            # 1) POST /api/ask on v1
            DraftAnswerPayload(
                answer_text=_V1_CLAIM,
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text=_V1_CLAIM,
                        claim_type="code_assertion",
                        entities=["AuthClient.create_token"],
                    )
                ],
            ),
            # 2) POST /api/verify-claims (stateless)
            DraftAnswerPayload(
                answer_text=_V1_CLAIM,
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text=_V1_CLAIM,
                        claim_type="code_assertion",
                        entities=["AuthClient.create_token"],
                    )
                ],
            ),
            # 3) POST /api/verify-claims (track_for_drift=True)
            DraftAnswerPayload(
                answer_text=_V1_CLAIM,
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text=_V1_CLAIM,
                        claim_type="code_assertion",
                        entities=["AuthClient.create_token"],
                    )
                ],
            ),
            # 4) Stage-2 auto-repair when v2 sync runs impact engine for QA answer
            DraftAnswerPayload(
                answer_text=_V2_CLAIM,
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text=_V2_CLAIM,
                        claim_type="code_assertion",
                        entities=["AuthClient.issue_token"],
                    )
                ],
            ),
        ]
    )

    connector_instances: list[_ScriptedConnector] = []

    def connector_factory(source: Source) -> _ScriptedConnector:
        conn = _ScriptedConnector(
            source.external_key,
            {
                "v1.0.0": (datetime(2026, 1, 1, tzinfo=UTC), _sample_v1_sections()),
                "v2.0.0": (datetime(2026, 2, 1, tzinfo=UTC), _sample_v2_sections_changed()),
            },
        )
        connector_instances.append(conn)
        return conn

    app = create_app(
        session_factory=sf,
        llm_client=llm,
        embedder=embedder,
        verifier=verifier,
        connector_factory=connector_factory,
        benchmark_results_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    unknown_sync = client.post(f"/api/sources/{uuid.uuid4()}/sync")
    assert unknown_sync.status_code == 404

    src_resp = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/docs",
            "display_name": "Acme Docs",
        },
    )
    source_id = src_resp.json()["id"]

    # Sync v1
    sync_v1 = client.post(f"/api/sources/{source_id}/sync", json={"version_id": "v1.0.0"})
    assert sync_v1.status_code == 200
    s1 = sync_v1.json()
    assert s1["status"] == "synced"
    assert s1["impact"] is not None
    assert s1["impact"]["candidates_checked"] == 0
    assert connector_instances[-1].closed is True

    # Duplicate sync returns already_exists without re-running impact
    sync_dup = client.post(f"/api/sources/{source_id}/sync", json={"version_id": "v1.0.0"})
    assert sync_dup.status_code == 200
    assert sync_dup.json()["status"] == "already_exists"
    assert sync_dup.json()["impact"] is None

    # GET /api/sources reflects latest snapshot version and impact_status
    sources = client.get("/api/sources").json()
    assert sources[0]["latest_snapshot_version"] == "v1.0.0"
    assert sources[0]["latest_impact_status"] == "completed"

    # Ask verified question (empty rejected)
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422
    ask_resp = client.post(
        "/api/ask",
        json={
            "question": "How do I issue OAuth tokens?",
            "source_ids": [source_id],
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["status"] == "verified"
    assert "AuthClient.create_token" in ask_data["answer_text"]
    assert len(ask_data["claims"]) == 1
    assert ask_data["claims"][0]["evidence"][0]["source_version"] == "v1.0.0"
    assert ask_data["claims"][0]["evidence"][0]["source_external_key"] == "acme/docs"
    qa_answer_id = ask_data["id"]

    # Verify claims statelessly (default track_for_drift=False)
    with sf() as session:
        count_before = session.scalar(select(func.count()).select_from(Answer))
    vc_stateless = client.post(
        "/api/verify-claims",
        json={
            "draft_text": _V1_CLAIM,
            "source_ids": [source_id],
        },
    )
    assert vc_stateless.status_code == 200
    assert vc_stateless.json()["status"] == "verified"
    assert vc_stateless.json()["answer_id"] is None
    with sf() as session:
        assert session.scalar(select(func.count()).select_from(Answer)) == count_before

    # Verify claims with track_for_drift=True persists external_draft
    vc_tracked = client.post(
        "/api/verify-claims",
        json={
            "draft_text": _V1_CLAIM,
            "source_ids": [source_id],
            "track_for_drift": True,
        },
    )
    assert vc_tracked.status_code == 200
    draft_id = vc_tracked.json()["answer_id"]
    assert draft_id is not None

    # Sync v2 (empty body omitted? pass explicit version_id or empty body -> latest v2.0.0)
    sync_v2 = client.post(f"/api/sources/{source_id}/sync")
    assert sync_v2.status_code == 200
    s2 = sync_v2.json()
    assert s2["status"] == "synced"
    assert s2["diffs_created"] >= 1
    assert s2["impact"]["candidates_checked"] == 2
    assert s2["impact"]["auto_repaired"] == 1
    assert s2["impact"]["stale_drafts"] == 1

    # Drift inbox contains both the auto-repaired QA answer and the stale external draft
    inbox_resp = client.get("/api/drift-inbox")
    assert inbox_resp.status_code == 200
    inbox = inbox_resp.json()
    assert inbox["total"] == 2
    assert inbox["counts_by_status"]["superseded"] == 1
    assert inbox["counts_by_status"]["stale"] == 1

    by_id = {item["answer_id"]: item for item in inbox["items"]}
    qa_item = by_id[qa_answer_id]
    assert qa_item["status"] == "superseded"
    assert "AuthClient.create_token" in qa_item["old_answer_text"]
    assert qa_item["repaired_answer_text"] is not None
    assert "AuthClient.issue_token" in qa_item["repaired_answer_text"]
    assert qa_item["snapshot_version"] == "v2.0.0"
    assert qa_item["trigger_type"] == "citation_lineage"
    assert qa_item["reason"]

    draft_item = by_id[draft_id]
    assert draft_item["status"] == "stale"
    assert draft_item["repaired_answer_text"] is None

    # Filtering by status & source_id works, invalid status returns 400
    stale_only = client.get("/api/drift-inbox", params={"status": "stale", "source_id": source_id})
    assert stale_only.status_code == 200
    assert stale_only.json()["total"] == 1
    assert stale_only.json()["items"][0]["answer_id"] == draft_id
    # counts_by_status still reflects full source scope for UI tab badges
    assert stale_only.json()["counts_by_status"]["superseded"] == 1

    assert client.get("/api/drift-inbox", params={"status": "bogus"}).status_code == 400

    # Sync health reports completed runs
    health = client.get("/api/health/sync-runs")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert hdata["db_ok"] is True
    assert hdata["sources_count"] == 1
    assert hdata["snapshots_count"] == 2
    assert len(hdata["recent_runs"]) >= 4


def test_review_mutations_and_conflict_sections_and_error_mapping(tmp_path: Path) -> None:
    from truthgraph.api.app import create_app

    sf = _make_sqlite_session_factory()
    with sf() as session:
        src = Source(connector_type="github_docs", external_key="acme/api", display_name="Acme API")
        session.add(src)
        session.flush()
        snap_v1 = Snapshot(
            source_id=src.id,
            version_id="v1.0",
            published_at=datetime(2026, 1, 1, tzinfo=UTC),
            impact_status="completed",
        )
        snap_v2 = Snapshot(
            source_id=src.id,
            version_id="v2.0",
            published_at=datetime(2026, 2, 1, tzinfo=UTC),
            impact_status="completed",
        )
        session.add_all([snap_v1, snap_v2])
        session.flush()
        sec_v1 = Section(
            snapshot_id=snap_v1.id,
            source_id=src.id,
            section_key="docs/limits.md#rate",
            title="Rate Limit",
            content="Limit is 100 req/min.",
            content_hash="h1",
            valid_from=snap_v1.published_at,
            is_current=False,
        )
        sec_v2 = Section(
            snapshot_id=snap_v2.id,
            source_id=src.id,
            section_key="docs/limits.md#rate",
            title="Rate Limit",
            content="Limit is 60 req/min.",
            content_hash="h2",
            valid_from=snap_v2.published_at,
            is_current=True,
        )
        session.add_all([sec_v1, sec_v2])
        session.flush()

        def _make_review_answer(question: str, text_val: str) -> Answer:
            ans = Answer(
                artifact_type="qa",
                question=question,
                temporal_intent="current_state",
                answer_text=text_val,
                status="needs_review",
            )
            session.add(ans)
            session.flush()
            cl = Claim(
                answer_id=ans.id,
                claim_index=0,
                claim_type="verifiable_fact",
                claim_text=text_val,
                entities=[],
                verification_status="supported",
                nli_score=0.9,
                verifier_model="mock-nli",
                thresholds_version="v1",
            )
            session.add(cl)
            session.flush()
            session.add(
                ClaimEvidence(
                    claim_id=cl.id,
                    section_id=sec_v1.id,
                    section_key=sec_v1.section_key,
                    source_id=src.id,
                    relation="verified_support",
                    nli_label="entailment",
                    nli_score=0.9,
                    verifier_model="mock-nli",
                )
            )
            session.add(
                InvalidationEvent(
                    snapshot_id=snap_v2.id,
                    answer_id=ans.id,
                    trigger_type="citation_lineage",
                    reason="Repair failed t0 verification gate",
                    old_status="verified",
                    new_status="needs_review",
                )
            )
            return ans

        a_approve = _make_review_answer("Q1", "Old limit is 100 req/min.")
        session.add(
            CandidateRepair(
                answer_id=a_approve.id,
                snapshot_id=snap_v2.id,
                candidate_text="Updated limit is 60 req/min.",
                failure_reason="Repair failed t0 verification gate with status=needs_review",
                conflicting_section_ids=[sec_v2.id],
            )
        )
        a_keep = _make_review_answer("Q2", "Old limit is 100 req/min.")
        a_archive = _make_review_answer("Q3", "Old limit is 100 req/min.")
        a_no_candidate = _make_review_answer("Q4", "Old limit is 100 req/min.")
        session.commit()
        ids = {
            "approve": str(a_approve.id),
            "keep": str(a_keep.id),
            "archive": str(a_archive.id),
            "no_candidate": str(a_no_candidate.id),
        }

    app = create_app(
        session_factory=sf,
        llm_client=FakeLLMClient(),
        embedder=HashFakeEmbeddingProvider(),
        verifier=MockNLIVerifier(),
        benchmark_results_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    inbox = client.get("/api/drift-inbox").json()
    target = next(item for item in inbox["items"] if item["answer_id"] == ids["approve"])
    assert target["candidate_text"] == "Updated limit is 60 req/min."
    assert "t0 verification gate" in target["candidate_failure_reason"]
    assert len(target["conflicting_sections"]) == 1
    assert target["conflicting_sections"][0]["section_key"] == "docs/limits.md#rate"
    assert target["conflicting_sections"][0]["version_id"] == "v2.0"

    # 404 on unknown answer IDs
    missing_id = str(uuid.uuid4())
    assert client.post(f"/api/answers/{missing_id}/approve-candidate").status_code == 404
    assert client.post(f"/api/answers/{missing_id}/keep-original").status_code == 404
    assert client.post(f"/api/answers/{missing_id}/archive").status_code == 404

    # 409 when approving a needs_review answer without a pending candidate
    assert client.post(f"/api/answers/{ids['no_candidate']}/approve-candidate").status_code == 409

    # Approve candidate -> returns promoted verified_override answer; repeating returns 409
    approved = client.post(f"/api/answers/{ids['approve']}/approve-candidate")
    assert approved.status_code == 200
    assert approved.json()["status"] == "verified_override"
    assert approved.json()["answer_text"] == "Updated limit is 60 req/min."
    assert client.post(f"/api/answers/{ids['approve']}/approve-candidate").status_code == 409

    # Keep original -> verified_override; repeating returns 409
    kept = client.post(f"/api/answers/{ids['keep']}/keep-original")
    assert kept.status_code == 200
    assert kept.json()["status"] == "verified_override"
    assert client.post(f"/api/answers/{ids['keep']}/keep-original").status_code == 409

    # Archive -> archived; repeating returns 409
    archived = client.post(f"/api/answers/{ids['archive']}/archive")
    assert archived.status_code == 200
    assert archived.json()["status"] == "archived"
    assert client.post(f"/api/answers/{ids['archive']}/archive").status_code == 409


def test_benchmarks_latest_and_degraded_health_and_secret_hygiene(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from truthgraph.api.app import create_app

    sf = _make_sqlite_session_factory()
    bench_path = tmp_path / "latest.json"
    fake_secret = "SUPER_SECRET_TOKEN_XYZ_987654"

    app = create_app(
        session_factory=sf,
        llm_client=FakeLLMClient(responses=[LLMError(f"boom {fake_secret}")]),
        embedder=HashFakeEmbeddingProvider(),
        verifier=MockNLIVerifier(),
        connector_factory=lambda s: _ScriptedConnector(
            s.external_key,
            {"v1.0": (datetime(2026, 1, 1, tzinfo=UTC), _sample_v1_sections())},
            fail_with=RuntimeError(f"upstream failed with {fake_secret}"),
        ),
        benchmark_results_path=bench_path,
    )
    client = TestClient(app)

    # Missing benchmark file -> 404 with clear detail
    missing = client.get("/api/benchmarks/latest")
    assert missing.status_code == 404
    assert "evals.runner" in missing.json()["detail"]

    # Present benchmark file -> 200 verbatim JSON
    sample_report = {"schema_version": "1.0", "mode": "smoke", "baselines": {"truthgraph_full": {}}}
    bench_path.write_text(json.dumps(sample_report), encoding="utf-8")
    found = client.get("/api/benchmarks/latest")
    assert found.status_code == 200
    assert found.json() == sample_report

    # Failed sync run degrades health
    src_id = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/fail",
            "display_name": "Acme Fail",
        },
    ).json()["id"]
    with caplog.at_level("DEBUG"):
        failed = client.post(f"/api/sources/{src_id}/sync")
    assert failed.status_code == 200
    assert failed.json()["status"] == "failed"
    assert failed.json()["impact"] is None
    assert fake_secret not in failed.text
    assert fake_secret not in caplog.text

    health = client.get("/api/health/sync-runs").json()
    assert health["status"] == "degraded"
    assert health["failed_runs"] == 1
    assert fake_secret not in json.dumps(health)
    assert health["recent_runs"][0]["error_message"] == (
        "Pipeline run failed; details redacted from API response"
    )

    # /api/ask with LLMError fails closed without leaking secret
    with sf() as session:
        src = session.get(Source, uuid.UUID(src_id))
        assert src is not None
        snap = Snapshot(
            source_id=src.id,
            version_id="v1.0",
            published_at=datetime(2026, 1, 1, tzinfo=UTC),
            impact_status="completed",
        )
        session.add(snap)
        session.flush()
        session.add(
            Section(
                snapshot_id=snap.id,
                source_id=src.id,
                section_key="docs/a.md#a",
                title="A",
                content="Hello world docs.",
                content_hash="abc",
                valid_from=snap.published_at,
                is_current=True,
            )
        )
        leaky_ans = Answer(
            artifact_type="qa",
            question="Leak test?",
            temporal_intent="current_state",
            answer_text="Old answer.",
            status="needs_review",
        )
        session.add(leaky_ans)
        session.flush()
        session.add(
            CandidateRepair(
                answer_id=leaky_ans.id,
                snapshot_id=snap.id,
                candidate_text="Candidate.",
                failure_reason=f"Repair LLM generation failed (LLMError): boom {fake_secret}",
                conflicting_section_ids=[],
            )
        )
        session.add(
            InvalidationEvent(
                snapshot_id=snap.id,
                answer_id=leaky_ans.id,
                trigger_type="supersession_error",
                reason=(
                    "Upstream Bearer tok_abc123 ghp_secret999 github_pat_xyz "
                    "AIzaFakeKey sk-test123 key=mysecret https://user:pass@example.com/repo"
                ),
                old_status="verified",
                new_status="needs_review",
            )
        )
        session.commit()

    inbox = client.get("/api/drift-inbox").json()
    inbox_blob = json.dumps(inbox)
    for leaked in (
        fake_secret,
        "tok_abc123",
        "ghp_secret999",
        "github_pat_xyz",
        "AIzaFakeKey",
        "sk-test123",
        "mysecret",
        "user:pass",
    ):
        assert leaked not in inbox_blob
    assert inbox["items"][0]["candidate_failure_reason"] == (
        "Repair LLM generation failed (LLMError)"
    )

    ask_fail = client.post("/api/ask", json={"question": "Hello?"})
    assert ask_fail.status_code == 200
    assert ask_fail.json()["status"] == "blocked"
    assert fake_secret not in ask_fail.text
    assert fake_secret not in caplog.text


def test_mcp_server_tools_validation_and_readonly_enforcement() -> None:
    from truthgraph.mcp_server import create_mcp_server, readonly_session

    sf = _make_sqlite_session_factory()
    embedder = HashFakeEmbeddingProvider()
    verifier = MockNLIVerifier(
        default_scores=NLIScores(entailment=0.92, neutral=0.05, contradiction=0.03)
    )

    with sf() as session:
        src = Source(
            connector_type="github_docs",
            external_key="pydantic/pydantic",
            display_name="Pydantic",
        )
        session.add(src)
        session.flush()
        snap = Snapshot(
            source_id=src.id,
            version_id="v2.10.0",
            published_at=datetime(2026, 1, 1, tzinfo=UTC),
            impact_status="completed",
        )
        session.add(snap)
        session.flush()
        sec = Section(
            snapshot_id=snap.id,
            source_id=src.id,
            section_key="docs/fields.md#field",
            title="Fields",
            content="Use `Field(max_length=64)` on BaseModel attributes.",
            content_hash="hash1",
            embedding=embedder.embed_texts(
                ["Fields\n\nUse `Field(max_length=64)` on BaseModel attributes."]
            )[0],
            entities=["Field", "BaseModel"],
            valid_from=snap.published_at,
            is_current=True,
        )
        session.add(sec)
        session.flush()
        stale_draft = Answer(
            artifact_type="external_draft",
            question=None,
            temporal_intent="current_state",
            answer_text="Legacy draft text.",
            status="stale",
        )
        session.add(stale_draft)
        session.flush()
        session.add(
            InvalidationEvent(
                snapshot_id=snap.id,
                answer_id=stale_draft.id,
                trigger_type="citation_lineage",
                reason="Source updated",
                old_status="verified",
                new_status="stale",
            )
        )
        session.commit()
        source_uuid = str(src.id)
        stale_id = str(stale_draft.id)

    llm = FakeLLMClient(
        responses=[
            DraftAnswerPayload(
                answer_text="Use `Field(max_length=64)` on BaseModel attributes.",
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text="Use `Field(max_length=64)` on BaseModel attributes.",
                        claim_type="code_assertion",
                        entities=["Field", "BaseModel"],
                    )
                ],
            ),
            DraftAnswerPayload(
                answer_text="Use `Field(max_length=64)` on BaseModel attributes.",
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text="Use `Field(max_length=64)` on BaseModel attributes.",
                        claim_type="code_assertion",
                        entities=["Field", "BaseModel"],
                    )
                ],
            ),
            DraftAnswerPayload(
                answer_text="Use `Field(max_length=64)` on BaseModel attributes.",
                temporal_intent="current_state",
                claims=[
                    DecomposedClaim(
                        claim_text="Use `Field(max_length=64)` on BaseModel attributes.",
                        claim_type="code_assertion",
                        entities=["Field", "BaseModel"],
                    )
                ],
            ),
        ]
    )

    server = create_mcp_server(
        session_factory=sf,
        llm_client=llm,
        embedder=embedder,
        verifier=verifier,
    )

    async def _run() -> None:
        tools = await server.list_tools()
        tool_map = {t.name: t for t in tools}
        assert set(tool_map.keys()) == {"ask_verified", "verify_claims", "list_stale_answers"}
        assert tool_map["list_stale_answers"].annotations is not None
        assert tool_map["list_stale_answers"].annotations.read_only_hint is True

        # Pydantic input validation rejects blank, invalid status, unknown source, extra fields
        with pytest.raises(Exception, match="validation|empty|blank|character"):
            await server.call_tool("ask_verified", {"question": "   "})
        with pytest.raises(Exception, match="validation|empty|blank|character"):
            await server.call_tool("verify_claims", {"draft_text": ""})
        with pytest.raises(Exception, match="validation|status|literal"):
            await server.call_tool("list_stale_answers", {"status": "not_a_status"})
        with pytest.raises(Exception, match="Unknown source"):
            await server.call_tool(
                "ask_verified",
                {"question": "How?", "source_filter": ["missing/repo"]},
            )

        # ask_verified using external_key in source_filter
        ask_res = _parse_mcp_json(
            await server.call_tool(
                "ask_verified",
                {
                    "question": "How do I constrain Field length?",
                    "source_filter": ["pydantic/pydantic"],
                    "as_of_version": "v2.10.0",
                },
            )
        )
        assert ask_res["status"] == "verified"
        assert "v2.10.0" in ask_res["source_versions"]
        assert ask_res["claims"][0]["nli_score"] >= 0.9

        # verify_claims default stateless
        with sf() as s:
            before = s.scalar(select(func.count()).select_from(Answer))
        vc_stateless = _parse_mcp_json(
            await server.call_tool(
                "verify_claims",
                {
                    "draft_text": "Use `Field(max_length=64)` on BaseModel attributes.",
                    "source_filter": [source_uuid],
                },
            )
        )
        assert vc_stateless["status"] == "verified"
        assert vc_stateless["answer_id"] is None
        with sf() as s:
            assert s.scalar(select(func.count()).select_from(Answer)) == before

        # verify_claims opt-in persistence
        vc_tracked = _parse_mcp_json(
            await server.call_tool(
                "verify_claims",
                {
                    "draft_text": "Use `Field(max_length=64)` on BaseModel attributes.",
                    "source_filter": ["pydantic/pydantic"],
                    "track_for_drift": True,
                },
            )
        )
        assert vc_tracked["answer_id"] is not None
        with sf() as s:
            assert s.scalar(select(func.count()).select_from(Answer)) == before + 1

        # list_stale_answers returns stale item without mutating DB
        with sf() as s:
            ans_before = s.scalar(select(func.count()).select_from(Answer))
            evt_before = s.scalar(select(func.count()).select_from(InvalidationEvent))
            run_before = s.scalar(select(func.count()).select_from(SyncRun))
        stale_res = _parse_mcp_json(
            await server.call_tool(
                "list_stale_answers",
                {"source_id": "pydantic/pydantic", "status": "stale"},
            )
        )
        assert stale_res["total"] == 1
        assert stale_res["items"][0]["answer_id"] == stale_id
        with sf() as s:
            assert s.scalar(select(func.count()).select_from(Answer)) == ans_before
            assert s.scalar(select(func.count()).select_from(InvalidationEvent)) == evt_before
            assert s.scalar(select(func.count()).select_from(SyncRun)) == run_before

    asyncio.run(_run())

    # Database-level read-only enforcement rejects writes inside readonly_session,
    # and restores writability on pooled SQLite connection afterward.
    with readonly_session(sf) as ro_session:
        with pytest.raises(OperationalError, match="readonly"):
            ro_session.execute(
                text(
                    "INSERT INTO sources "
                    "(id, connector_type, external_key, display_name, "
                    "sync_interval_minutes, config_json) "
                    "VALUES (:id, 'github_docs', 'evil/write', 'Evil', 60, '{}')"
                ),
                {"id": uuid.uuid4().hex},
            )

    with sf() as rw_session:
        rw_session.add(
            Source(
                connector_type="github_docs",
                external_key="after/readonly",
                display_name="After Readonly",
            )
        )
        rw_session.commit()


def test_companion_skill_md_exists_with_valid_frontmatter() -> None:
    skill_path = Path(__file__).resolve().parent.parent / "skills" / "truthgraph" / "SKILL.md"
    assert skill_path.is_file()
    content = skill_path.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    parts = content.split("---", 2)
    assert len(parts) == 3
    frontmatter = parts[1]
    assert "name: truthgraph" in frontmatter
    assert "description:" in frontmatter
    for tool_name in ("ask_verified", "verify_claims", "list_stale_answers"):
        assert tool_name in parts[2]


def test_sync_resumes_interrupted_impact_and_skips_completed(tmp_path: Path) -> None:
    from truthgraph.api.app import create_app

    sf = _make_sqlite_session_factory()
    embedder = HashFakeEmbeddingProvider()
    verifier = MockNLIVerifier(
        default_scores=NLIScores(entailment=0.92, neutral=0.05, contradiction=0.03)
    )
    llm = FakeLLMClient([])

    def connector_factory(source: Source) -> _ScriptedConnector:
        return _ScriptedConnector(
            source.external_key,
            {
                "v1.0.0": (datetime(2026, 1, 1, tzinfo=UTC), _sample_v1_sections()),
            },
        )

    app = create_app(
        session_factory=sf,
        llm_client=llm,
        embedder=embedder,
        verifier=verifier,
        connector_factory=connector_factory,
        benchmark_results_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    bench_404 = client.get("/api/benchmarks/latest")
    assert bench_404.status_code == 404
    assert bench_404.json()["detail"] == (
        "No benchmark results found. Run: python -m evals.runner --mode smoke --mock"
    )

    src_resp = client.post(
        "/api/sources",
        json={
            "connector_type": "github_docs",
            "external_key": "acme/resume-docs",
            "display_name": "Acme Resume Docs",
        },
    )
    assert src_resp.status_code == 201
    source_id = src_resp.json()["id"]

    first_sync = client.post(f"/api/sources/{source_id}/sync", json={"version_id": "v1.0.0"})
    assert first_sync.status_code == 200
    assert first_sync.json()["status"] == "synced"
    snap_id = uuid.UUID(first_sync.json()["snapshot_id"])

    # Already-completed snapshot must not re-run impact analysis.
    completed_resync = client.post(f"/api/sources/{source_id}/sync", json={"version_id": "v1.0.0"})
    assert completed_resync.status_code == 200
    assert completed_resync.json()["status"] == "already_exists"
    assert completed_resync.json()["impact"] is None

    # Failed, pending, and running snapshots must resume impact analysis on re-sync.
    for stuck_status in ("failed", "pending", "running"):
        with sf() as session:
            snap = session.get(Snapshot, snap_id)
            assert snap is not None
            snap.impact_status = stuck_status
            session.commit()

        resumed = client.post(f"/api/sources/{source_id}/sync", json={"version_id": "v1.0.0"})
        assert resumed.status_code == 200
        body = resumed.json()
        assert body["status"] == "already_exists"
        assert body["snapshot_id"] == str(snap_id)
        assert body["impact"] is not None
        assert body["impact"]["snapshot_id"] == str(snap_id)

        with sf() as session:
            snap = session.get(Snapshot, snap_id)
            assert snap is not None
            assert snap.impact_status == "completed"


def test_source_schema_rejects_dot_segments_and_docs_path_null_defaults() -> None:
    from pydantic import ValidationError

    from truthgraph.api.app import build_default_connector
    from truthgraph.api.schemas import SourceCreateRequest

    for bad_key in ("./repo", "../repo", "owner/.", "owner/..", "./..", "../."):
        with pytest.raises(ValidationError, match=r"path segments|owner/repo"):
            SourceCreateRequest(
                connector_type="github_docs",
                external_key=bad_key,
                display_name="Bad Source",
            )

    source_null = Source(
        connector_type="github_docs",
        external_key="acme/docs",
        display_name="Acme Docs",
        config_json={"docs_path": None},
    )
    connector = build_default_connector(source_null)
    try:
        assert connector.docs_path == "docs"
    finally:
        connector.close()

    source_root = Source(
        connector_type="github_docs",
        external_key="acme/docs",
        display_name="Acme Docs",
        config_json={"docs_path": ""},
    )
    root_connector = build_default_connector(source_root)
    try:
        assert root_connector.docs_path == ""
    finally:
        root_connector.close()


def test_app_dependencies_lazy_init_is_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import threading
    import time

    app_module = importlib.import_module("truthgraph.api.app")

    counts = {"session": 0, "llm": 0, "embedder": 0, "verifier": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _make_counter(key: str, sentinel: object) -> Any:
        def _factory() -> object:
            time.sleep(0.02)
            with lock:
                counts[key] += 1
            return sentinel

        return _factory

    sentinels = {
        "session": object(),
        "llm": object(),
        "embedder": object(),
        "verifier": object(),
    }
    monkeypatch.setattr(
        app_module, "get_session_factory", _make_counter("session", sentinels["session"])
    )
    monkeypatch.setattr(
        app_module, "build_default_llm_client", _make_counter("llm", sentinels["llm"])
    )
    monkeypatch.setattr(
        app_module, "build_default_embedder", _make_counter("embedder", sentinels["embedder"])
    )
    monkeypatch.setattr(
        app_module, "build_default_verifier", _make_counter("verifier", sentinels["verifier"])
    )

    deps = app_module.AppDependencies()
    results: dict[str, list[object]] = {k: [] for k in sentinels}

    def _worker() -> None:
        barrier.wait()
        s = deps.resolve_session_factory()
        llm_obj = deps.resolve_llm()
        emb = deps.resolve_embedder()
        ver = deps.resolve_verifier()
        with lock:
            results["session"].append(s)
            results["llm"].append(llm_obj)
            results["embedder"].append(emb)
            results["verifier"].append(ver)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert counts == {"session": 1, "llm": 1, "embedder": 1, "verifier": 1}
    for key, sentinel in sentinels.items():
        assert results[key] == [sentinel] * 4


def test_sanitize_reason_redacts_repair_retrieval_failed() -> None:
    from truthgraph.api.routes import _sanitize_reason

    raw = "Repair retrieval failed (RuntimeError): secret token=ghp_12345"
    assert _sanitize_reason(raw) == "Repair retrieval failed (RuntimeError)"
