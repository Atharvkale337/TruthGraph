from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from truthgraph.demo import build_demo_app


def test_demo_health_and_sources_zero_env() -> None:
    app = build_demo_app()
    client = TestClient(app)

    health = client.get("/api/health/sync-runs")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["db_ok"] is True
    assert health_data["status"] == "ok"
    assert health_data["sources_count"] == 3
    assert health_data["failed_runs"] == 0
    assert health_data["total_runs"] == 6

    sources = client.get("/api/sources")
    assert sources.status_code == 200
    source_rows = sources.json()
    connector_types = {row["connector_type"] for row in source_rows}
    external_keys = {row["external_key"] for row in source_rows}
    assert connector_types == {"github_docs", "wikipedia"}
    assert external_keys == {"pydantic/pydantic", "fastapi/fastapi", "Nvidia"}


def test_demo_drift_inbox_and_approve_fastapi_candidate() -> None:
    app = build_demo_app()
    client = TestClient(app)

    inbox = client.get("/api/drift-inbox")
    assert inbox.status_code == 200
    data = inbox.json()
    statuses = {item["status"] for item in data["items"]}
    assert {"needs_review", "superseded", "stale"}.issubset(statuses)

    fastapi_item = next(
        item
        for item in data["items"]
        if item["status"] == "needs_review" and item["source_external_key"] == "fastapi/fastapi"
    )
    assert fastapi_item["candidate_text"] is not None
    assert "openapi_examples=" in fastapi_item["candidate_text"]
    assert fastapi_item["conflicting_sections"]

    pydantic_item = next(
        item
        for item in data["items"]
        if item["status"] == "superseded" and item["source_external_key"] == "pydantic/pydantic"
    )
    assert pydantic_item["is_auto_repaired"] is True
    assert "@field_validator" in (pydantic_item["repaired_answer_text"] or "")

    stale_item = next(
        item
        for item in data["items"]
        if item["status"] == "stale" and item["source_external_key"] == "Nvidia"
    )
    assert stale_item["artifact_type"] == "external_draft"
    assert "$60.9 billion" in stale_item["old_answer_text"]

    approve = client.post(f"/api/answers/{fastapi_item['answer_id']}/approve-candidate")
    assert approve.status_code == 200
    promoted = approve.json()
    assert promoted["status"] == "verified_override"
    assert "openapi_examples=" in promoted["answer_text"]
    assert promoted["parent_answer_id"] == fastapi_item["answer_id"]


def test_demo_ask_returns_verified_answer_with_atomic_claims() -> None:
    app = build_demo_app()
    client = TestClient(app)

    for question, expected_token in (
        ("How do I validate a field in Pydantic BaseModel?", "@field_validator"),
        ("How do I configure named OpenAPI examples in FastAPI Body?", "openapi_examples"),
        ("What was Nvidia fiscal year 2024 restated revenue?", "$60.922 billion"),
    ):
        resp = client.post("/api/ask", json={"question": question})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "verified", f"{question} returned {body}"
        assert expected_token in body["answer_text"]
        assert len(body["claims"]) >= 1
        assert all(claim["verification_status"] == "supported" for claim in body["claims"])
        assert all(claim["evidence"] for claim in body["claims"])


def test_demo_missing_benchmark_results_falls_back_cleanly(tmp_path: Path) -> None:
    app = build_demo_app(benchmark_results_path=tmp_path / "missing.json")
    client = TestClient(app)

    resp = client.get("/api/benchmarks/latest")
    assert resp.status_code == 404
