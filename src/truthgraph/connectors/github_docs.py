from __future__ import annotations

import base64
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from truthgraph.connectors.base import NormalizedSection, SnapshotPayload

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9\s_-]")
_SLUG_SEP_RE = re.compile(r"[\s-]+")
_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_ALLOWED_AUTH_HOSTS = frozenset(
    {"api.github.com", "github.com", "raw.githubusercontent.com"}
)


def _normalize_repo_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _clean_heading_text(raw: str) -> str:
    without_links = _MD_LINK_RE.sub(r"\1", raw)
    return without_links.replace("`", "").strip()


def _slugify_heading(title: str) -> str:
    lowered = _clean_heading_text(title).lower()
    stripped = _SLUG_INVALID_RE.sub("", lowered)
    slug = _SLUG_SEP_RE.sub("-", stripped).strip("-")
    return slug or "section"


def _unique_slug(base_slug: str, used_slugs: set[str]) -> str:
    if base_slug not in used_slugs:
        used_slugs.add(base_slug)
        return base_slug
    suffix = 1
    while f"{base_slug}-{suffix}" in used_slugs:
        suffix += 1
    candidate = f"{base_slug}-{suffix}"
    used_slugs.add(candidate)
    return candidate


def _parse_github_timestamp(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _extract_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    match = _LINK_NEXT_RE.search(link_header)
    return match.group(1) if match else None


def split_markdown_sections(
    file_path: str,
    markdown: str,
    base_url: str,
) -> list[NormalizedSection]:
    """Split Markdown by ATX headings into NormalizedSection entries.

    Ignores heading-like lines inside fenced code blocks, deduplicates repeated
    heading slugs with GitHub-style numeric suffixes, skips empty heading-only
    sections, and stores the heading text in title (not content) so heading
    renames preserve content_hash for `moved` diff detection.
    """
    norm_path = _normalize_repo_path(file_path)
    clean_base_url = base_url.split("#", 1)[0]

    sections: list[NormalizedSection] = []
    used_slugs: set[str] = set()
    heading_stack: list[tuple[int, str]] = []

    current_title: str | None = None
    current_level = 0
    current_path: list[str] = []
    buffer: list[str] = []
    saw_heading = False

    fence_char: str | None = None
    fence_len = 0

    def _flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        if current_title is None:
            if saw_heading:
                slug = _unique_slug("intro", used_slugs)
                section_key = f"{norm_path}#{slug}"
                url = f"{clean_base_url}#{slug}"
                title = "Intro"
            else:
                section_key = norm_path
                url = clean_base_url
                title = PurePosixPath(norm_path).stem or norm_path
            sections.append(
                NormalizedSection(
                    section_key=section_key,
                    title=title,
                    content=body,
                    url=url,
                    metadata={
                        "file_path": norm_path,
                        "heading_level": 0,
                        "heading_path": [],
                    },
                )
            )
            return

        slug = _unique_slug(_slugify_heading(current_title), used_slugs)
        sections.append(
            NormalizedSection(
                section_key=f"{norm_path}#{slug}",
                title=current_title,
                content=body,
                url=f"{clean_base_url}#{slug}",
                metadata={
                    "file_path": norm_path,
                    "heading_level": current_level,
                    "heading_path": list(current_path),
                },
            )
        )

    lines = markdown.splitlines()
    for line in lines:
        if fence_char is not None:
            buffer.append(line)
            if re.match(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = None
                fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            buffer.append(line)
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            if not saw_heading:
                saw_heading = True
            _flush()
            level = len(heading_match.group(1))
            title = _clean_heading_text(heading_match.group(2))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_title = title
            current_level = level
            current_path = [entry_title for _, entry_title in heading_stack]
            continue

        buffer.append(line)

    _flush()
    return sections


class GitHubDocsConnector:
    """SourceConnector fetching tagged GitHub releases and versioned Markdown docs."""

    def __init__(
        self,
        repo: str,
        docs_path: str = "docs",
        *,
        external_key: str | None = None,
        token: str | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        timeout: float = 30.0,
        api_base_url: str = "https://api.github.com",
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        parts = repo.strip().split("/")
        if len(parts) != 2 or not all(parts) or any(part in (".", "..") for part in parts):
            raise ValueError(f"Expected GitHub repo in 'owner/name' format, got: {repo!r}")
        self.repo = f"{parts[0]}/{parts[1]}"
        self.docs_path = _normalize_repo_path(docs_path)
        self.external_key = external_key or self.repo
        self._token = token
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.api_base_url = api_base_url.rstrip("/")
        self._sleep = sleep_fn
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)
        api_host = urlparse(self.api_base_url).hostname
        self._allowed_auth_hosts = _DEFAULT_ALLOWED_AUTH_HOSTS | ({api_host} if api_host else set())

    def __repr__(self) -> str:
        return (
            f"GitHubDocsConnector(repo={self.repo!r}, docs_path={self.docs_path!r}, "
            f"external_key={self.external_key!r}, has_token={bool(self._token)})"
        )

    def __enter__(self) -> GitHubDocsConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self, url: str) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "truthgraph/0.1",
        }
        host = urlparse(url).hostname
        if self._token and host in self._allowed_auth_hosts:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _retry_delay(self, response: httpx.Response | None, attempt: int) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, min(float(retry_after), 60.0))
                except ValueError:
                    pass
        return min(self.backoff_base * (2**attempt), 60.0)

    def _is_retryable_response(self, response: httpx.Response) -> bool:
        if response.status_code in _RETRYABLE_STATUS_CODES:
            return True
        if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            return True
        return False

    def _get_with_retry(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.get(url, params=params, headers=self._headers(url))
            except httpx.TransportError:
                if attempt >= self.max_retries:
                    raise
                self._sleep(self._retry_delay(None, attempt))
                continue

            if self._is_retryable_response(response) and attempt < self.max_retries:
                self._sleep(self._retry_delay(response, attempt))
                continue

            response.raise_for_status()
            return response

        raise RuntimeError(f"Exhausted retries fetching {url}")

    def _get_paginated(
        self, url: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        next_url: str | None = url
        next_params = params
        while next_url is not None:
            response = self._get_with_retry(next_url, params=next_params)
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError(f"Expected list response from {next_url}")
            results.extend(payload)
            next_url = _extract_next_link(response.headers.get("Link"))
            next_params = None
        return results

    def list_releases(self, per_page: int = 30) -> list[dict[str, Any]]:
        """List repository releases across all Link-header pages."""
        url = f"{self.api_base_url}/repos/{self.repo}/releases"
        return self._get_paginated(url, params={"per_page": per_page})

    def _fetch_markdown_file(self, path: str, ref: str) -> str:
        encoded_path = quote(path, safe="/")
        url = f"{self.api_base_url}/repos/{self.repo}/contents/{encoded_path}"
        data = self._get_with_retry(url, params={"ref": ref}).json()
        encoding = data.get("encoding")
        raw_content = data.get("content")
        if encoding == "base64" and raw_content:
            decoded = base64.b64decode(raw_content)
            return decoded.decode("utf-8", errors="replace")
        download_url = data.get("download_url")
        if download_url:
            return self._get_with_retry(download_url).text
        raise ValueError(
            f"GitHub content response for {path!r} had neither base64 nor download_url"
        )

    def _is_matching_doc_blob(self, item: dict[str, Any]) -> bool:
        if item.get("type") != "blob":
            return False
        path = item.get("path")
        if not isinstance(path, str) or not path.lower().endswith(".md"):
            return False
        if not self.docs_path:
            return True
        return path == self.docs_path or path.startswith(f"{self.docs_path}/")

    def fetch_snapshot(self, version_id: str | None = None) -> SnapshotPayload:
        """Fetch a normalized SnapshotPayload for a release tag (or latest release)."""
        if version_id is None:
            release_url = f"{self.api_base_url}/repos/{self.repo}/releases/latest"
        else:
            encoded_tag = quote(version_id, safe="")
            release_url = f"{self.api_base_url}/repos/{self.repo}/releases/tags/{encoded_tag}"

        release = self._get_with_retry(release_url).json()
        tag = str(release["tag_name"])
        published_at = _parse_github_timestamp(
            release.get("published_at") or release.get("created_at")
        )

        encoded_ref = quote(tag, safe="")
        tree_url = f"{self.api_base_url}/repos/{self.repo}/git/trees/{encoded_ref}"
        tree_payload = self._get_with_retry(tree_url, params={"recursive": "1"}).json()
        tree_items = tree_payload.get("tree", [])
        md_paths = sorted(item["path"] for item in tree_items if self._is_matching_doc_blob(item))

        sections: list[NormalizedSection] = []
        for path in md_paths:
            markdown = self._fetch_markdown_file(path, tag)
            base_url = f"https://github.com/{self.repo}/blob/{tag}/{path}"
            sections.extend(split_markdown_sections(path, markdown, base_url))

        return SnapshotPayload(
            external_key=self.external_key,
            version_id=tag,
            published_at=published_at,
            sections=sections,
            metadata={
                "repo": self.repo,
                "docs_path": self.docs_path,
                "release_name": release.get("name"),
                "release_url": release.get("html_url"),
                "tree_truncated": bool(tree_payload.get("truncated", False)),
                "files_fetched": len(md_paths),
            },
        )
