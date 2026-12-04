"""Time-window overlap checker and real-time edition invalidation ledger logic."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from patent_rag_vault.version_invalidator.contracts import (
    ACTIVE_EDITION_STATUSES,
    BlockedEditionRecord,
    EffectiveWindow,
    INACTIVE_EDITION_STATUSES,
    PatentEditionRecord,
    WindowOverlapConflict,
)


def parse_utc_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware UTC datetime."""
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format an aware datetime as canonical ISO-8601 UTC."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_window_bounds(window: EffectiveWindow) -> tuple[datetime, datetime | None]:
    """Validate that a half-open effective window has effective_from < effective_until."""
    start_dt = parse_utc_timestamp(window.effective_from)
    end_dt = parse_utc_timestamp(window.effective_until) if window.effective_until else None
    if end_dt is not None and end_dt <= start_dt:
        raise ValueError(
            f"Invalid effective window: effective_until ({window.effective_until}) "
            f"must be strictly after effective_from ({window.effective_from})"
        )
    return start_dt, end_dt


def compute_window_overlap(
    win_a: EffectiveWindow,
    win_b: EffectiveWindow,
) -> tuple[bool, str | None, str | None]:
    """Check whether half-open windows [s1, e1) and [s2, e2) overlap (TRAP-25).

    Adjacent intervals [t0, t1) and [t1, t2) do NOT overlap because upper bounds are exclusive.
    """
    s1, e1 = validate_window_bounds(win_a)
    s2, e2 = validate_window_bounds(win_b)

    max_start = max(s1, s2)
    if e1 is None and e2 is None:
        min_end = None
    elif e1 is None:
        min_end = e2
    elif e2 is None:
        min_end = e1
    else:
        min_end = min(e1, e2)

    if min_end is None or max_start < min_end:
        return True, format_utc_timestamp(max_start), format_utc_timestamp(min_end) if min_end else None
    return False, None, None


def detect_window_overlaps(
    doc_id: str,
    candidate_edition_id: str,
    candidate_window: EffectiveWindow,
    existing_editions: Sequence[PatentEditionRecord],
    ignore_edition_ids: set[str] | None = None,
) -> WindowOverlapConflict | None:
    """Detect conflicts against all non-withdrawn existing editions of the same patent."""
    ignored = ignore_edition_ids or set()
    conflicting: list[str] = []
    first_overlap_start: str | None = None
    first_overlap_end: str | None = None

    for existing in existing_editions:
        if existing.edition_id == candidate_edition_id or existing.edition_id in ignored:
            continue
        if existing.status.upper() in {"WITHDRAWN", "INVALIDATED", "REVOKED"}:
            continue
        existing_win = EffectiveWindow(
            effective_from=existing.effective_from,
            effective_until=existing.effective_until,
        )
        overlaps, ov_start, ov_end = compute_window_overlap(candidate_window, existing_win)
        if overlaps:
            conflicting.append(existing.edition_id)
            if first_overlap_start is None:
                first_overlap_start = ov_start
                first_overlap_end = ov_end

    if conflicting and first_overlap_start is not None:
        return WindowOverlapConflict(
            doc_id=doc_id,
            candidate_edition_id=candidate_edition_id,
            conflicting_edition_ids=tuple(sorted(conflicting)),
            overlap_start=first_overlap_start,
            overlap_end=first_overlap_end,
        )
    return None


def is_timestamp_in_window(as_of: str, window: EffectiveWindow) -> bool:
    """Return True iff effective_from <= as_of < effective_until."""
    probe = parse_utc_timestamp(as_of)
    start_dt, end_dt = validate_window_bounds(window)
    if probe < start_dt:
        return False
    if end_dt is not None and probe >= end_dt:
        return False
    return True


def evaluate_editions_at_timestamp(
    editions: Sequence[PatentEditionRecord],
    as_of: str,
) -> tuple[tuple[PatentEditionRecord, ...], tuple[BlockedEditionRecord, ...]]:
    """Partition candidate editions into active-valid vs. blocked/intercepted editions."""
    active: list[PatentEditionRecord] = []
    blocked: list[BlockedEditionRecord] = []

    ordered = sorted(editions, key=lambda item: (item.doc_id, item.effective_from, item.edition_id))
    for ed in ordered:
        status_upper = ed.status.upper()
        if status_upper in INACTIVE_EDITION_STATUSES:
            reason = ed.invalidated_reason or f"Edition status is {status_upper}"
            blocked.append(
                BlockedEditionRecord(
                    edition_id=ed.edition_id,
                    doc_id=ed.doc_id,
                    status=status_upper,
                    block_reason=reason,
                )
            )
            continue

        if status_upper not in ACTIVE_EDITION_STATUSES:
            blocked.append(
                BlockedEditionRecord(
                    edition_id=ed.edition_id,
                    doc_id=ed.doc_id,
                    status=status_upper,
                    block_reason=f"Unsupported edition lifecycle state {status_upper}",
                )
            )
            continue

        window = EffectiveWindow(ed.effective_from, ed.effective_until)
        if not is_timestamp_in_window(as_of, window):
            blocked.append(
                BlockedEditionRecord(
                    edition_id=ed.edition_id,
                    doc_id=ed.doc_id,
                    status=status_upper,
                    block_reason=(
                        f"Timestamp {as_of} outside effective window "
                        f"[{ed.effective_from}, {ed.effective_until or 'INF'})"
                    ),
                )
            )
            continue

        active.append(ed)

    return tuple(active), tuple(blocked)
