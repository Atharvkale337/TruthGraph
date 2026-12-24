from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True)
class NormalizedSection:
    """Source-agnostic normalized documentation section."""

    section_key: str
    title: str
    content: str
    url: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SnapshotPayload:
    """Normalized point-in-time snapshot emitted by a SourceConnector."""

    external_key: str
    version_id: str
    published_at: datetime
    sections: list[NormalizedSection]
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SourceConnector(Protocol):
    """Contract implemented by all live public-source connectors."""

    def fetch_snapshot(self, version_id: str | None = None) -> SnapshotPayload:
        """Fetch a normalized snapshot for version_id, or the latest release if None."""
        ...
