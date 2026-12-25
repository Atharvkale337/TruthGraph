from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote, urlparse

import httpx

from truthgraph.connectors.base import NormalizedSection, SnapshotPayload

DEFAULT_WIKIPEDIA_API_BASE_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "TruthGraph/1.1 (https://github.com/Atharvkale337/TruthGraph; research-drift-monitor)"
)
WIKIPEDIA_LICENSE = "CC BY-SA 4.0"
MAX_WIKIPEDIA_TITLE_LENGTH = 256

ChangeHint = Literal["evolution", "correction", "noise", "unknown"]

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1"})

_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_SELF_CLOSING_REF_RE = re.compile(r"<ref\b[^>]*/>", re.IGNORECASE)
_PAIRED_REF_RE = re.compile(r"<ref\b[^>]*>[\s\S]*?</ref>", re.IGNORECASE)
_WIKILINK_PIPED_RE = re.compile(r"\[\[([^\[\]|]+)\|([^\[\]]+)\]\]")
_WIKILINK_SIMPLE_RE = re.compile(r"\[\[([^\[\]|]+)\]\]")
_BOLD_ITALIC_RE = re.compile(r"'''''(.+?)'''''")
_BOLD_RE = re.compile(r"'''(.+?)'''")
_ITALIC_RE = re.compile(r"''(.+?)''")
_IGNORED_LINK_PREFIXES = ("file:", "image:", "category:")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9\s_-]")
_SLUG_SEP_RE = re.compile(r"[\s_-]+")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_REVID_RE = re.compile(r"^[0-9]+$")

_CORRECTION_CUE_RE = re.compile(
    r"\b(?:correction|corrected|restated|errata|fix\s+wrong|rv|revert(?:ed)?)\b"
)
_EVOLUTION_CUE_RE = re.compile(
    r"\b(?:new\s+ceo|appointed|acquired|updated|2025|2026)\b"
)
_NOISE_CUE_RE = re.compile(
    r"\b(?:typo|copyedit|copy\s+edit|grammar|spelling|formatting)\b"
)


def validate_wikipedia_page_title(page_title: str) -> str:
    """Validate and trim a Wikipedia page title against traversal and control chars."""
    cleaned = page_title.strip()
    if not cleaned:
        raise ValueError("Wikipedia page_title must not be empty or whitespace")
    if len(cleaned) > MAX_WIKIPEDIA_TITLE_LENGTH:
        raise ValueError(
            f"Wikipedia page_title must be at most {MAX_WIKIPEDIA_TITLE_LENGTH} characters"
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("Wikipedia page_title must not contain control characters")
    if "\\" in cleaned:
        raise ValueError("Wikipedia page_title must not contain backslashes")
    if cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError("Wikipedia page_title must not start or end with '/'")
    if any(segment in (".", "..") for segment in cleaned.split("/")):
        raise ValueError(
            f"Wikipedia page_title must not contain '.' or '..' path segments, got: {page_title!r}"
        )
    return cleaned


def _slugify(text: str) -> str:
    lowered = text.lower()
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


def _replace_piped_link(match: re.Match[str]) -> str:
    target = match.group(1).strip().lower()
    if target.startswith(_IGNORED_LINK_PREFIXES):
        return ""
    return match.group(2).strip()


def _replace_simple_link(match: re.Match[str]) -> str:
    target = match.group(1).strip()
    if target.lower().startswith(_IGNORED_LINK_PREFIXES):
        return ""
    return target


def _strip_wikitext(raw: str) -> str:
    """Lightly strip MediaWiki markup so embeddings and NLI receive clean prose."""
    text = _HTML_COMMENT_RE.sub("", raw)
    # Remove self-closing <ref .../> before paired <ref>...</ref> so prose between them survives.
    text = _SELF_CLOSING_REF_RE.sub("", text)
    text = _PAIRED_REF_RE.sub("", text)
    for _ in range(5):
        updated = _WIKILINK_PIPED_RE.sub(_replace_piped_link, text)
        updated = _WIKILINK_SIMPLE_RE.sub(_replace_simple_link, updated)
        if updated == text:
            break
        text = updated
    text = _BOLD_ITALIC_RE.sub(r"\1", text)
    text = _BOLD_RE.sub(r"\1", text)
    text = _ITALIC_RE.sub(r"\1", text)
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    return _MULTI_BLANK_RE.sub("\n\n", cleaned)


def _parse_mediawiki_timestamp(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def classify_edit_comment(comment: str) -> ChangeHint:
    """Classify a Wikipedia edit comment into a coarse drift-triage hint."""
    lowered = comment.strip().lower()
    if not lowered:
        return "unknown"
    # Check factual reversal and evolution cues before noise so mixed edits are never buried.
    if _CORRECTION_CUE_RE.search(lowered):
        return "correction"
    if _EVOLUTION_CUE_RE.search(lowered):
        return "evolution"
    if _NOISE_CUE_RE.search(lowered):
        return "noise"
    return "unknown"


def split_wikitext_sections(
    page_title: str,
    wikitext: str,
    page_url: str,
    revid: str,
    *,
    edit_comment: str = "",
) -> list[NormalizedSection]:
    """Split MediaWiki wikitext into NormalizedSection records with CC BY-SA 4.0 metadata."""
    validated_title = validate_wikipedia_page_title(page_title)
    title_slug = _slugify(validated_title)
    clean_page_url = page_url.split("#", 1)[0]
    revid_str = str(revid)

    sections: list[NormalizedSection] = []
    used_slugs: set[str] = {"lead"}
    heading_stack: list[tuple[int, str]] = []

    current_title: str | None = None
    current_level = 0
    current_path: list[str] = []
    buffer: list[str] = []

    def _flush() -> None:
        raw_body = "\n".join(buffer)
        buffer.clear()
        body = _strip_wikitext(raw_body)
        if not body:
            return
        if current_title is None:
            sections.append(
                NormalizedSection(
                    section_key=f"{title_slug}#lead",
                    title=validated_title,
                    content=body,
                    url=clean_page_url,
                    metadata={
                        "license": WIKIPEDIA_LICENSE,
                        "source_url": clean_page_url,
                        "revision_id": revid_str,
                        "edit_comment": edit_comment,
                        "heading_level": 0,
                        "heading_path": [validated_title],
                    },
                )
            )
            return

        slug = _unique_slug(_slugify(current_title), used_slugs)
        sections.append(
            NormalizedSection(
                section_key=f"{title_slug}#{slug}",
                title=current_title,
                content=body,
                url=f"{clean_page_url}#{slug}",
                metadata={
                    "license": WIKIPEDIA_LICENSE,
                    "source_url": clean_page_url,
                    "revision_id": revid_str,
                    "edit_comment": edit_comment,
                    "heading_level": current_level,
                    "heading_path": [validated_title, *current_path],
                },
            )
        )

    for line in wikitext.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            _flush()
            level = len(heading_match.group(1))
            heading_title = _strip_wikitext(heading_match.group(2)) or "Section"
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_title))
            current_title = heading_title
            current_level = level
            current_path = [entry_title for _, entry_title in heading_stack]
            continue
        buffer.append(line)

    _flush()
    return sections


class WikipediaConnector:
    """SourceConnector fetching live or historical Wikipedia revisions via MediaWiki API."""

    def __init__(
        self,
        page_title: str,
        *,
        external_key: str | None = None,
        api_base_url: str = DEFAULT_WIKIPEDIA_API_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.page_title = validate_wikipedia_page_title(page_title)
        self.external_key = external_key or self.page_title
        self.api_base_url = api_base_url.rstrip("/")
        parsed_api = urlparse(self.api_base_url)
        api_host = parsed_api.hostname
        is_https = parsed_api.scheme == "https" and bool(api_host)
        is_local_http = parsed_api.scheme == "http" and api_host in _LOCAL_HTTP_HOSTS
        if not (is_https or is_local_http):
            raise ValueError(
                "api_base_url must use https (or http on localhost/127.0.0.1), "
                f"got: {api_base_url!r}"
            )
        cleaned_ua = user_agent.strip()
        if not cleaned_ua or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned_ua):
            raise ValueError("user_agent must be non-empty and free of control characters")
        self.user_agent = cleaned_ua
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._origin = f"{parsed_api.scheme}://{parsed_api.netloc}"
        self._sleep = sleep_fn
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        return (
            f"WikipediaConnector(page_title={self.page_title!r}, "
            f"external_key={self.external_key!r})"
        )

    def __enter__(self) -> WikipediaConnector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }

    def _retry_delay(self, response: httpx.Response | None, attempt: int) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, min(float(retry_after), 60.0))
                except ValueError:
                    pass
        return min(self.backoff_base * (2**attempt), 60.0)

    def _get_with_retry(self, url: str, params: dict[str, str]) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.get(url, params=params, headers=self._headers())
            except httpx.TransportError:
                if attempt >= self.max_retries:
                    raise
                self._sleep(self._retry_delay(None, attempt))
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._sleep(self._retry_delay(response, attempt))
                continue

            response.raise_for_status()
            return response

        raise RuntimeError(f"Exhausted retries fetching {url}")

    def _build_page_urls(self, title: str, revid: str) -> tuple[str, str]:
        underscored = title.replace(" ", "_")
        page_url = f"{self._origin}/wiki/{quote(underscored, safe='/:(),')}"
        revision_url = (
            f"{self._origin}/w/index.php?title={quote(underscored, safe='')}&oldid={revid}"
        )
        return page_url, revision_url

    def fetch_snapshot(self, version_id: str | None = None) -> SnapshotPayload:
        """Fetch a normalized SnapshotPayload for a Wikipedia revision id or latest revision."""
        params: dict[str, str] = {
            "action": "query",
            "prop": "revisions",
            "rvprop": "ids|timestamp|comment|content",
            "rvslots": "main",
            "format": "json",
            "formatversion": "2",
        }
        if version_id is not None:
            cleaned_revid = version_id.strip()
            if not _REVID_RE.match(cleaned_revid) or int(cleaned_revid) <= 0:
                raise ValueError(
                    "Wikipedia version_id must be a positive numeric revision ID, "
                    f"got: {version_id!r}"
                )
            params["revids"] = cleaned_revid
        else:
            params["titles"] = self.page_title

        payload = self._get_with_retry(self.api_base_url, params=params).json()
        query = payload.get("query") if isinstance(payload, dict) else None
        if not isinstance(query, dict):
            raise ValueError("MediaWiki API response missing 'query' object")
        if query.get("badrevids"):
            raise ValueError(f"Wikipedia revision not found for version_id={version_id!r}")

        pages = query.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError(f"Wikipedia page not found for {self.page_title!r}")
        page: dict[str, Any] = pages[0]
        if page.get("missing"):
            raise ValueError(f"Wikipedia page not found: {self.page_title!r}")

        revisions = page.get("revisions")
        if not isinstance(revisions, list) or not revisions:
            raise ValueError(f"Wikipedia response contained no revisions for {self.page_title!r}")
        revision: dict[str, Any] = revisions[0]

        revid = revision.get("revid")
        if revid is None:
            raise ValueError("Wikipedia revision response missing 'revid'")
        revid_str = str(revid)

        slots = revision.get("slots")
        main_slot = slots.get("main") if isinstance(slots, dict) else None
        wikitext = main_slot.get("content") if isinstance(main_slot, dict) else None
        if not isinstance(wikitext, str):
            raise ValueError("Wikipedia revision response missing 'slots.main.content'")

        raw_title = page.get("title")
        canonical_title = (
            validate_wikipedia_page_title(raw_title)
            if isinstance(raw_title, str) and raw_title.strip()
            else self.page_title
        )
        edit_comment = str(revision.get("comment") or "")
        published_at = _parse_mediawiki_timestamp(revision.get("timestamp"))
        page_url, revision_url = self._build_page_urls(canonical_title, revid_str)
        sections = split_wikitext_sections(
            canonical_title,
            wikitext,
            page_url,
            revid_str,
            edit_comment=edit_comment,
        )

        return SnapshotPayload(
            external_key=self.external_key,
            version_id=revid_str,
            published_at=published_at,
            sections=sections,
            metadata={
                "license": WIKIPEDIA_LICENSE,
                "source_url": page_url,
                "revision_url": revision_url,
                "page_title": canonical_title,
                "page_id": page.get("pageid"),
                "revision_id": revid_str,
                "edit_comment": edit_comment,
                "change_hint": classify_edit_comment(edit_comment),
            },
        )
