from __future__ import annotations

import base64
import json
from datetime import UTC, datetime

import httpx
import pytest

from truthgraph.connectors.base import SourceConnector
from truthgraph.connectors.github_docs import GitHubDocsConnector, split_markdown_sections
from truthgraph.ingestion.diff_engine import compute_section_diffs


def _b64(text: str) -> str:
    raw = base64.b64encode(text.encode("utf-8")).decode("ascii")
    # Match GitHub API formatting with embedded newlines
    return "\n".join(raw[i : i + 60] for i in range(0, len(raw), 60))


def test_split_markdown_sections_hierarchy_fences_duplicates_and_preamble():
    markdown = """Intro text before the first heading.

# Validators

Overview of Pydantic validators.

## Field Validators

```python
# Not a heading inside fenced code
@field_validator("name")
def check(v):
    return v
```

~~~bash
# Also not a heading inside tilde fence
pytest --strict
~~~

## Examples

First example body.

## Examples

Second example body.

## Empty Parent

### Child Section

Child content here.
"""
    sections = split_markdown_sections(
        "./docs/validators.md",
        markdown,
        "https://github.com/pydantic/pydantic/blob/v2.10.0/docs/validators.md",
    )

    keys = [s.section_key for s in sections]
    assert keys == [
        "docs/validators.md#intro",
        "docs/validators.md#validators",
        "docs/validators.md#field-validators",
        "docs/validators.md#examples",
        "docs/validators.md#examples-1",
        "docs/validators.md#child-section",
    ]
    assert sections[0].content == "Intro text before the first heading."
    assert sections[1].title == "Validators"
    assert sections[1].url == (
        "https://github.com/pydantic/pydantic/blob/v2.10.0/docs/validators.md#validators"
    )
    assert sections[2].metadata["heading_path"] == ["Validators", "Field Validators"]
    assert "# Not a heading inside fenced code" in sections[2].content
    assert "# Also not a heading inside tilde fence" in sections[2].content
    assert sections[4].content == "Second example body."
    assert sections[5].metadata["heading_level"] == 3
    assert sections[5].metadata["heading_path"] == ["Validators", "Empty Parent", "Child Section"]


def test_split_markdown_sections_headingless_file_and_empty_file():
    assert (
        split_markdown_sections("docs/empty.md", "   \n\n  ", "https://example.com/empty.md") == []
    )
    sections = split_markdown_sections(
        "docs/plain.md",
        "Plain markdown document without headings.",
        "https://example.com/plain.md",
    )
    assert len(sections) == 1
    assert sections[0].section_key == "docs/plain.md"
    assert sections[0].url == "https://example.com/plain.md"
    assert sections[0].content == "Plain markdown document without headings."


def test_split_markdown_heading_rename_integrates_with_diff_engine_as_moved():
    base_url = "https://github.com/pydantic/pydantic/blob/v2/docs/validators.md"
    old_secs = split_markdown_sections(
        "docs/validators.md",
        "## Validator\n\nUse custom functions to validate fields.\n",
        base_url,
    )
    new_secs = split_markdown_sections(
        "docs/validators.md",
        "## Field Validators\n\nUse custom functions to validate fields.\n",
        base_url,
    )
    diffs = compute_section_diffs(old_secs, new_secs, {})
    assert len(diffs) == 1
    assert diffs[0].diff_type == "moved"
    assert diffs[0].old_keys == ["docs/validators.md#validator"]
    assert diffs[0].new_keys == ["docs/validators.md#field-validators"]


def test_github_docs_connector_fetch_snapshot_latest_and_pinned():
    seen_headers: list[httpx.Headers] = []
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        seen_urls.append(str(request.url))
        path = request.url.path
        if path == "/repos/pydantic/pydantic/releases/latest":
            return httpx.Response(
                200,
                json={
                    "tag_name": "v2.10.0",
                    "published_at": "2024-11-20T12:00:00Z",
                    "html_url": "https://github.com/pydantic/pydantic/releases/tag/v2.10.0",
                    "name": "v2.10.0",
                },
            )
        if path == "/repos/pydantic/pydantic/releases/tags/v2.9.0":
            return httpx.Response(
                200,
                json={
                    "tag_name": "v2.9.0",
                    "published_at": "2024-09-05T10:30:00Z",
                    "html_url": "https://github.com/pydantic/pydantic/releases/tag/v2.9.0",
                    "name": "v2.9.0",
                },
            )
        if path.startswith("/repos/pydantic/pydantic/git/trees/"):
            return httpx.Response(
                200,
                json={
                    "truncated": False,
                    "tree": [
                        {"path": "README.md", "type": "blob"},
                        {"path": "docs", "type": "tree"},
                        {"path": "docs/image.png", "type": "blob"},
                        {"path": "docs/validators.md", "type": "blob"},
                        {"path": "docs/large.md", "type": "blob"},
                        {"path": "docs_other/ignore.md", "type": "blob"},
                    ],
                },
            )
        if path == "/repos/pydantic/pydantic/contents/docs/validators.md":
            return httpx.Response(
                200,
                json={
                    "encoding": "base64",
                    "content": _b64("## Field Validators\n\nUse `@field_validator` in v2.\n"),
                },
            )
        if path == "/repos/pydantic/pydantic/contents/docs/large.md":
            return httpx.Response(
                200,
                json={
                    "encoding": "none",
                    "content": "",
                    "download_url": "https://raw.githubusercontent.com/pydantic/pydantic/v2.10.0/docs/large.md",
                },
            )
        if path == "/pydantic/pydantic/v2.10.0/docs/large.md":
            return httpx.Response(200, text="## Large Doc\n\nFetched via download_url.\n")
        return httpx.Response(404, json={"message": "Not Found"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    secret_token = "ghp_super_secret_token_value"
    connector = GitHubDocsConnector(
        repo="pydantic/pydantic",
        docs_path="docs",
        token=secret_token,
        client=client,
    )
    assert isinstance(connector, SourceConnector)
    assert secret_token not in repr(connector)
    assert secret_token not in str(connector)

    snapshot = connector.fetch_snapshot(None)
    assert snapshot.external_key == "pydantic/pydantic"
    assert snapshot.version_id == "v2.10.0"
    assert snapshot.published_at == datetime(2024, 11, 20, 12, 0, tzinfo=UTC)
    assert [s.section_key for s in snapshot.sections] == [
        "docs/large.md#large-doc",
        "docs/validators.md#field-validators",
    ]
    assert snapshot.sections[0].content == "Fetched via download_url."
    assert snapshot.sections[1].content == "Use `@field_validator` in v2."
    assert snapshot.metadata["tree_truncated"] is False
    assert all(h.get("authorization") == f"Bearer {secret_token}" for h in seen_headers)

    pinned = connector.fetch_snapshot("v2.9.0")
    assert pinned.version_id == "v2.9.0"
    assert pinned.published_at == datetime(2024, 9, 5, 10, 30, tzinfo=UTC)
    assert any("ref=v2.9.0" in u for u in seen_urls)

    # Injected client must NOT be closed by connector.close()
    connector.close()
    assert not client.is_closed
    client.close()


def test_github_docs_connector_pagination_and_retry_backoff():
    calls: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if request.url.path == "/repos/fastapi/fastapi/releases":
            page = request.url.params.get("page", "1")
            if page == "1":
                if calls.count(url) == 1:
                    return httpx.Response(429, headers={"Retry-After": "1.5"}, json={})
                return httpx.Response(
                    200,
                    headers={
                        "Link": (
                            "<https://api.github.com/repos/fastapi/fastapi/releases"
                            '?per_page=2&page=2>; rel="next", '
                            "<https://api.github.com/repos/fastapi/fastapi/releases"
                            '?per_page=2&page=2>; rel="last"'
                        )
                    },
                    content=json.dumps([{"tag_name": "0.115.0"}, {"tag_name": "0.114.0"}]),
                )
            if page == "2":
                if calls.count(url) == 1:
                    return httpx.Response(503, json={"message": "Service Unavailable"})
                return httpx.Response(
                    200,
                    content=json.dumps([{"tag_name": "0.113.0"}]),
                )
        if request.url.path == "/repos/fastapi/fastapi/releases/tags/missing":
            return httpx.Response(404, json={"message": "Not Found"})
        if request.url.path == "/repos/fastapi/fastapi/releases/tags/flaky":
            if len([c for c in calls if "tags/flaky" in c]) == 1:
                raise httpx.ConnectError("transient network error", request=request)
            return httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "0"},
                json={"message": "rate limit exceeded"},
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    secret_token = "ghp_never_leak_me"
    connector = GitHubDocsConnector(
        repo="fastapi/fastapi",
        token=secret_token,
        max_retries=2,
        backoff_base=0.25,
        client=client,
        sleep_fn=sleeps.append,
    )

    releases = connector.list_releases(per_page=2)
    assert [r["tag_name"] for r in releases] == ["0.115.0", "0.114.0", "0.113.0"]
    assert sleeps == [1.5, 0.25]

    # Non-retryable 404 fails immediately without sleeping or leaking token
    sleeps.clear()
    with pytest.raises(httpx.HTTPStatusError) as exc_404:
        connector.fetch_snapshot("missing")
    assert exc_404.value.response.status_code == 404
    assert sleeps == []
    assert secret_token not in str(exc_404.value)

    # TransportError + rate-limit 403 retry and then fail loudly after max_retries
    with pytest.raises(httpx.HTTPStatusError) as exc_403:
        connector.fetch_snapshot("flaky")
    assert exc_403.value.response.status_code == 403
    assert sleeps == [0.25, 0.5]
    assert secret_token not in str(exc_403.value)
    client.close()


@pytest.mark.parametrize("bad_repo", ["./repo", "../repo", "owner/.", "owner/..", "./..", "../."])
def test_github_docs_connector_rejects_dot_segments(bad_repo: str) -> None:
    with pytest.raises(ValueError, match="owner/name"):
        GitHubDocsConnector(repo=bad_repo)


@pytest.mark.parametrize(
    "bad_docs_path",
    ["../secret", "docs/../secret", "./../secret", "docs\\..\\secret", ".."],
)
def test_github_docs_connector_rejects_docs_path_traversal(bad_docs_path: str) -> None:
    with pytest.raises(ValueError, match=r"\.\."):
        GitHubDocsConnector(repo="owner/repo", docs_path=bad_docs_path)
    with pytest.raises(ValueError, match=r"\.\."):
        split_markdown_sections(bad_docs_path, "# Title\n\nBody\n", "https://example.com/doc.md")


def test_github_docs_connector_omits_auth_over_http_and_validates_api_base_url() -> None:
    with pytest.raises(ValueError, match="https"):
        GitHubDocsConnector(repo="owner/repo", api_base_url="http://example.com")

    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json=[{"tag_name": "v1.0.0"}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = GitHubDocsConnector(
        repo="owner/repo",
        token="ghp_never_send_plaintext",
        api_base_url="http://localhost:8000",
        client=client,
    )
    assert "Authorization" not in connector._headers("http://api.github.com/repos/owner/repo")
    assert "Authorization" not in connector._headers("https://localhost:8000/repos/owner/repo")
    assert connector.list_releases() == [{"tag_name": "v1.0.0"}]
    assert seen_auth == [None]
    client.close()


@pytest.mark.parametrize(
    "bad_next_url",
    [
        "https://evil.example/repos/owner/repo/releases?page=2",
        "http://api.github.com/repos/owner/repo/releases?page=2",
    ],
)
def test_github_docs_connector_rejects_untrusted_or_http_next_link(bad_next_url: str) -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"Link": f'<{bad_next_url}>; rel="next"'},
            json=[{"tag_name": "v1.0.0"}],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = GitHubDocsConnector(repo="owner/repo", token="ghp_secret", client=client)
    with pytest.raises(ValueError, match="untrusted or non-HTTPS"):
        connector.list_releases()
    assert len(seen_urls) == 1
    client.close()


@pytest.mark.parametrize(
    "bad_download_url",
    [
        "https://evil.example/owner/repo/v1.0.0/docs/a.md",
        "http://raw.githubusercontent.com/owner/repo/v1.0.0/docs/a.md",
    ],
)
def test_github_docs_connector_rejects_untrusted_or_http_download_url(
    bad_download_url: str,
) -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/repos/owner/repo/releases/tags/v1.0.0":
            return httpx.Response(
                200,
                json={"tag_name": "v1.0.0", "published_at": "2024-01-01T00:00:00Z"},
            )
        if request.url.path == "/repos/owner/repo/git/trees/v1.0.0":
            return httpx.Response(
                200,
                json={"truncated": False, "tree": [{"path": "docs/a.md", "type": "blob"}]},
            )
        if request.url.path == "/repos/owner/repo/contents/docs/a.md":
            return httpx.Response(
                200,
                json={"encoding": "none", "content": "", "download_url": bad_download_url},
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = GitHubDocsConnector(repo="owner/repo", token="ghp_secret", client=client)
    with pytest.raises(ValueError, match="untrusted or non-HTTPS"):
        connector.fetch_snapshot("v1.0.0")
    assert all(bad_download_url != url for url in seen_urls)
    client.close()


def test_github_docs_connector_enforces_max_pages_cap() -> None:
    requests_made = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_made
        requests_made += 1
        next_page = requests_made + 1
        return httpx.Response(
            200,
            headers={
                "Link": (
                    f"<https://api.github.com/repos/owner/repo/releases"
                    f'?page={next_page}>; rel="next"'
                )
            },
            json=[{"tag_name": f"v{requests_made}"}],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = GitHubDocsConnector(repo="owner/repo", client=client)

    with pytest.raises(ValueError, match="max_pages=50"):
        connector.list_releases()
    assert requests_made == 50

    requests_made = 0
    with pytest.raises(ValueError, match="max_pages=2"):
        connector.list_releases(max_pages=2)
    assert requests_made == 2
    client.close()
