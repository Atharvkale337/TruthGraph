from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from truthgraph.connectors import WikipediaConnector, split_wikitext_sections
from truthgraph.connectors.base import SourceConnector
from truthgraph.connectors.wikipedia import (
    DEFAULT_USER_AGENT,
    WIKIPEDIA_LICENSE,
    classify_edit_comment,
)
from truthgraph.db.models import Source
from truthgraph.db.session import Base
from truthgraph.llm.client import FakeLLMClient
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider
from truthgraph.ml.nli import MockNLIVerifier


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


def _mediawiki_response(
    *,
    title: str = "Nvidia",
    pageid: int = 21319,
    revid: int = 123456789,
    timestamp: str = "2026-01-15T12:30:00Z",
    comment: str = "Updated 2026 revenue summary",
    wikitext: str,
) -> dict[str, Any]:
    return {
        "query": {
            "pages": [
                {
                    "pageid": pageid,
                    "ns": 0,
                    "title": title,
                    "revisions": [
                        {
                            "revid": revid,
                            "timestamp": timestamp,
                            "comment": comment,
                            "slots": {
                                "main": {
                                    "contentmodel": "wikitext",
                                    "contentformat": "text/x-wiki",
                                    "content": wikitext,
                                }
                            },
                        }
                    ],
                }
            ]
        }
    }


def test_split_wikitext_sections_lead_headings_markup_duplicates_and_attribution() -> None:
    wikitext = """'''Nvidia''' is an American [[Fabless manufacturing|fabless]] \
[[GPU]] company.<ref name="bio"/>
<!-- internal editor comment -->
[[File:Nvidia logo.svg|thumb|See [[GPU|graphics processor]]]]
It designs GPUs.<ref name="rev">Annual report citation.</ref>

== History ==
Founded in 1993 by ''Jensen Huang''.<ref>SEC filing</ref>

=== Early years ===
First chip launched in 1995.

== Empty heading ==

== History ==
Second history block with '''bold''' text.

== Lead ==
Section literally named Lead.
"""
    page_url = "https://en.wikipedia.org/wiki/Nvidia"
    sections = split_wikitext_sections(
        "Nvidia",
        wikitext,
        page_url,
        "123456",
        edit_comment="Updated history",
    )

    assert [s.section_key for s in sections] == [
        "nvidia#lead",
        "nvidia#history",
        "nvidia#early-years",
        "nvidia#history-1",
        "nvidia#lead-1",
    ]
    assert sections[0].content == (
        "Nvidia is an American fabless GPU company.\n\nIt designs GPUs."
    )
    assert "File:" not in sections[0].content
    assert "<ref" not in sections[0].content
    assert "<!--" not in sections[0].content
    assert sections[0].url == page_url

    assert sections[1].title == "History"
    assert sections[1].content == "Founded in 1993 by Jensen Huang."
    assert sections[1].url == f"{page_url}#history"
    assert sections[1].metadata["heading_level"] == 2
    assert sections[1].metadata["heading_path"] == ["Nvidia", "History"]

    assert sections[2].metadata["heading_level"] == 3
    assert sections[2].metadata["heading_path"] == ["Nvidia", "History", "Early years"]

    assert sections[3].content == "Second history block with bold text."
    assert sections[3].url == f"{page_url}#history-1"

    assert sections[4].title == "Lead"
    assert sections[4].section_key == "nvidia#lead-1"

    for section in sections:
        assert section.metadata["license"] == WIKIPEDIA_LICENSE
        assert section.metadata["source_url"] == page_url
        assert section.metadata["revision_id"] == "123456"
        assert section.metadata["edit_comment"] == "Updated history"

    assert (
        split_wikitext_sections("Nvidia", "  \n<ref>only ref</ref>\n ", page_url, "1") == []
    )


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("Fixed typo in lead", "noise"),
        ("Minor copyedit and grammar cleanup", "noise"),
        ("Spelling and formatting", "noise"),
        ("Correction: revenue restated", "correction"),
        ("Corrected date of founding", "correction"),
        ("Errata: fix wrong CEO tenure", "correction"),
        ("rv vandalism", "correction"),
        ("Revert unsourced claim", "correction"),
        ("New CEO appointed effective Q1", "evolution"),
        ("Acquired competitor in 2025", "evolution"),
        ("Updated 2026 guidance", "evolution"),
        ("Updated 2025 figures and fixed typo", "evolution"),
        ("Corrected 2025 earnings", "correction"),
        ("Observed curve in chart", "unknown"),
        ("Added external link", "unknown"),
        ("", "unknown"),
    ],
)
def test_classify_edit_comment(comment: str, expected: str) -> None:
    assert classify_edit_comment(comment) == expected


def test_wikipedia_connector_fetch_latest_and_pinned_revision() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.params.get("revids") == "998877":
            return httpx.Response(
                200,
                json=_mediawiki_response(
                    revid=998877,
                    timestamp="2025-05-01T08:00:00Z",
                    comment="rv incorrect figure",
                    wikitext="'''Nvidia''' earned $60 billion.<ref>10-K</ref>",
                ),
            )
        return httpx.Response(
            200,
            json=_mediawiki_response(
                revid=123456789,
                timestamp="2026-01-15T12:30:00Z",
                comment="Updated 2026 revenue summary",
                wikitext="'''Nvidia''' is a [[GPU]] maker.\n\n== Products ==\nBlackwell GPUs.",
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = WikipediaConnector("Nvidia", client=client)
    assert isinstance(connector, SourceConnector)

    latest = connector.fetch_snapshot()
    assert latest.external_key == "Nvidia"
    assert latest.version_id == "123456789"
    assert latest.published_at == datetime(2026, 1, 15, 12, 30, tzinfo=UTC)
    assert [s.section_key for s in latest.sections] == ["nvidia#lead", "nvidia#products"]
    assert latest.metadata["license"] == WIKIPEDIA_LICENSE
    assert latest.metadata["source_url"] == "https://en.wikipedia.org/wiki/Nvidia"
    assert latest.metadata["revision_id"] == "123456789"
    assert latest.metadata["edit_comment"] == "Updated 2026 revenue summary"
    assert latest.metadata["change_hint"] == "evolution"

    first_req = seen_requests[0]
    assert first_req.headers["user-agent"] == DEFAULT_USER_AGENT
    assert first_req.url.params["action"] == "query"
    assert first_req.url.params["prop"] == "revisions"
    assert first_req.url.params["rvprop"] == "ids|timestamp|comment|content"
    assert first_req.url.params["rvslots"] == "main"
    assert first_req.url.params["format"] == "json"
    assert first_req.url.params["formatversion"] == "2"
    assert first_req.url.params["titles"] == "Nvidia"

    pinned = connector.fetch_snapshot("998877")
    assert pinned.version_id == "998877"
    assert pinned.published_at == datetime(2025, 5, 1, 8, 0, tzinfo=UTC)
    assert pinned.sections[0].content == "Nvidia earned $60 billion."
    assert pinned.metadata["change_hint"] == "correction"
    assert seen_requests[1].url.params["revids"] == "998877"
    assert "titles" not in seen_requests[1].url.params

    # Injected client must not be closed by connector.close().
    connector.close()
    assert not client.is_closed
    client.close()


def test_wikipedia_connector_retries_on_429_and_caps_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "120"}, json={})
        if attempts == 2:
            return httpx.Response(503, json={})
        return httpx.Response(
            200,
            json=_mediawiki_response(wikitext="'''Nvidia''' designs GPUs."),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = WikipediaConnector(
        "Nvidia",
        max_retries=2,
        backoff_base=0.5,
        client=client,
        sleep_fn=sleeps.append,
    )
    snapshot = connector.fetch_snapshot()
    assert snapshot.version_id == "123456789"
    assert attempts == 3
    assert sleeps == [60.0, 1.0]
    client.close()


def test_wikipedia_connector_handles_missing_page_and_bad_revid() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("revids") == "42":
            return httpx.Response(200, json={"query": {"badrevids": {"42": {"revid": 42}}}})
        return httpx.Response(
            200,
            json={"query": {"pages": [{"ns": 0, "title": "Nope", "missing": True}]}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = WikipediaConnector("Nope", client=client)
    with pytest.raises(ValueError, match="not found"):
        connector.fetch_snapshot()
    with pytest.raises(ValueError, match="revision not found"):
        connector.fetch_snapshot("42")
    with pytest.raises(ValueError, match="positive numeric revision ID"):
        connector.fetch_snapshot("not-a-revid")
    client.close()


@pytest.mark.parametrize(
    "bad_title",
    [
        "",
        "   ",
        "..",
        "../bad",
        "foo/../bar",
        "foo/.",
        "./bad",
        "/Nvidia",
        "Nvidia/",
        "foo\\bar",
        "bad\ntitle",
        "bad\x00title",
        "a" * 257,
    ],
)
def test_wikipedia_connector_rejects_invalid_titles(bad_title: str) -> None:
    with pytest.raises(ValueError):
        WikipediaConnector(bad_title)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://en.wikipedia.org/w/api.php",
        "http://example.com/w/api.php",
        "ftp://en.wikipedia.org/w/api.php",
    ],
)
def test_wikipedia_connector_rejects_non_https_urls(bad_url: str) -> None:
    with pytest.raises(ValueError, match="https"):
        WikipediaConnector("Nvidia", api_base_url=bad_url)


def test_wikipedia_connector_allows_localhost_http_for_mocks() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_mediawiki_response(wikitext="Local mock body."))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = WikipediaConnector(
        "Nvidia",
        api_base_url="http://127.0.0.1:8080/w/api.php",
        client=client,
    )
    snap = connector.fetch_snapshot()
    assert snap.metadata["source_url"] == "http://127.0.0.1:8080/wiki/Nvidia"
    client.close()


def test_api_registers_wikipedia_source_and_validates_key(tmp_path: Path) -> None:
    from truthgraph.api.app import build_default_connector, create_app

    sf = _make_sqlite_session_factory()
    app = create_app(
        session_factory=sf,
        llm_client=FakeLLMClient(),
        embedder=HashFakeEmbeddingProvider(),
        verifier=MockNLIVerifier(),
        benchmark_results_path=tmp_path / "missing.json",
    )
    client = TestClient(app)

    accepted = client.post(
        "/api/sources",
        json={
            "connector_type": "wikipedia",
            "external_key": "Nvidia",
            "display_name": "Nvidia (Wikipedia)",
        },
    )
    assert accepted.status_code == 201
    body = accepted.json()
    assert body["connector_type"] == "wikipedia"
    assert body["external_key"] == "Nvidia"

    short_accepted = client.post(
        "/api/sources",
        json={
            "connector_type": "wikipedia",
            "external_key": "AI",
            "display_name": "AI (Wikipedia)",
        },
    )
    assert short_accepted.status_code == 201

    for bad_key in ("../bad", "a/../b", "/Nvidia", "Nvidia/", "bad\ntitle", "x" * 257):
        rejected = client.post(
            "/api/sources",
            json={
                "connector_type": "wikipedia",
                "external_key": bad_key,
                "display_name": "Invalid Wikipedia",
            },
        )
        assert rejected.status_code == 422, f"Expected 422 for {bad_key!r}, got {rejected.text}"

    source = Source(
        connector_type="wikipedia",
        external_key="Nvidia",
        display_name="Nvidia (Wikipedia)",
        config_json={},
    )
    connector = build_default_connector(source)
    try:
        assert isinstance(connector, WikipediaConnector)
        assert connector.page_title == "Nvidia"
        assert connector.external_key == "Nvidia"
    finally:
        connector.close()
