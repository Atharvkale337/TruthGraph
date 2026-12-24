from __future__ import annotations

from enum import StrEnum


class AnswerStatus(StrEnum):
    """Formal 7-state lifecycle for persisted TRUTHGRAPH answers."""

    VERIFIED = "verified"
    VERIFIED_OVERRIDE = "verified_override"
    STALE = "stale"
    NEEDS_REVIEW = "needs_review"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


ACTIVE_DRIFT_STATUSES: frozenset[AnswerStatus] = frozenset(
    {AnswerStatus.VERIFIED, AnswerStatus.VERIFIED_OVERRIDE}
)

TERMINAL_STATUSES: frozenset[AnswerStatus] = frozenset(
    {AnswerStatus.SUPERSEDED, AnswerStatus.ARCHIVED}
)

ALLOWED_TRANSITIONS: dict[AnswerStatus, frozenset[AnswerStatus]] = {
    AnswerStatus.VERIFIED: frozenset(
        {
            AnswerStatus.STALE,
            AnswerStatus.NEEDS_REVIEW,
            AnswerStatus.SUPERSEDED,
            AnswerStatus.ARCHIVED,
        }
    ),
    AnswerStatus.VERIFIED_OVERRIDE: frozenset(
        {
            AnswerStatus.STALE,
            AnswerStatus.NEEDS_REVIEW,
            AnswerStatus.SUPERSEDED,
            AnswerStatus.ARCHIVED,
        }
    ),
    AnswerStatus.STALE: frozenset(
        {
            AnswerStatus.SUPERSEDED,
            AnswerStatus.NEEDS_REVIEW,
            AnswerStatus.ARCHIVED,
        }
    ),
    AnswerStatus.NEEDS_REVIEW: frozenset(
        {
            AnswerStatus.VERIFIED_OVERRIDE,
            AnswerStatus.SUPERSEDED,
            AnswerStatus.ARCHIVED,
        }
    ),
    AnswerStatus.BLOCKED: frozenset({AnswerStatus.ARCHIVED}),
    AnswerStatus.SUPERSEDED: frozenset(),
    AnswerStatus.ARCHIVED: frozenset(),
}


class InvalidStateTransitionError(ValueError):
    """Raised when an answer lifecycle transition violates the 7-state machine."""

    def __init__(self, current: AnswerStatus, target: AnswerStatus) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Invalid answer status transition: {current.value} -> {target.value}")


def transition_answer_status(current: AnswerStatus, target: AnswerStatus) -> AnswerStatus:
    """Validate and return the next AnswerStatus, raising on disallowed transitions."""
    current_status = AnswerStatus(current)
    target_status = AnswerStatus(target)
    if target_status not in ALLOWED_TRANSITIONS[current_status]:
        raise InvalidStateTransitionError(current_status, target_status)
    return target_status
