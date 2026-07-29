from __future__ import annotations

import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any


STATE_DEFAULTS = {
    "mood": "neutral",
    "energy": 0.55,
    "attention": 0.55,
    "communication_drive": 0.45,
    "restraint": 0.55,
    "disturbance_concern": 0.50,
    "interaction_quality": 0.50,
    "relationship_warmth": 0.50,
    "state_note": "",
}
STATE_FLOAT_FIELDS = {
    "energy",
    "attention",
    "communication_drive",
    "restraint",
    "disturbance_concern",
    "interaction_quality",
    "relationship_warmth",
}
PREFERENCE_DEFAULTS = {
    "overall_proactivity": "medium",
    "suggested_min_interval_seconds": 1800,
    "suggested_max_interval_seconds": 7200,
    "allow_range_override": True,
    "quiet_hours_enabled": False,
    "quiet_hours_start": "23:00",
    "quiet_hours_end": "08:00",
    "allow_urgent_override": True,
    "allow_self_sharing": True,
    "no_response_strategy": "follow_persona",
}
PLAN_EXACT_WAKE_WINDOW_SECONDS = 60
PLAN_NEAR_WAKE_WINDOW_SECONDS = 3 * 60 * 60
PLAN_NEAR_PURPOSE_SIMILARITY_THRESHOLD = 0.50
PLAN_BROAD_WAKE_WINDOW_SECONDS = 12 * 60 * 60
PLAN_BROAD_PURPOSE_SIMILARITY_THRESHOLD = 0.68


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime | None = None) -> str:
    return (value or utc_now()).astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_plan_time(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError("scheduled_for is required")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed.astimezone(timezone.utc)


def normalize_plan_purpose(value: str) -> str:
    return "".join(re.findall(r"[\w]+", str(value or "").casefold(), flags=re.UNICODE))


def plan_purpose_similarity(left: str, right: str) -> float:
    left_normalized = normalize_plan_purpose(left)
    right_normalized = normalize_plan_purpose(right)
    if not left_normalized or not right_normalized:
        return 0.0
    sequence_score = SequenceMatcher(
        None,
        left_normalized,
        right_normalized,
    ).ratio()
    left_bigrams = {
        left_normalized[index : index + 2]
        for index in range(max(1, len(left_normalized) - 1))
    }
    right_bigrams = {
        right_normalized[index : index + 2]
        for index in range(max(1, len(right_normalized) - 1))
    }
    denominator = len(left_bigrams) + len(right_bigrams)
    dice_score = (
        2 * len(left_bigrams & right_bigrams) / denominator
        if denominator
        else 0.0
    )
    return max(sequence_score, dice_score)


def plans_are_equivalent(
    existing_purpose: str,
    existing_scheduled_for: str | datetime,
    candidate_purpose: str,
    candidate_scheduled_for: str | datetime,
    *,
    exact_window_seconds: int = PLAN_EXACT_WAKE_WINDOW_SECONDS,
    near_window_seconds: int = PLAN_NEAR_WAKE_WINDOW_SECONDS,
    near_similarity_threshold: float = PLAN_NEAR_PURPOSE_SIMILARITY_THRESHOLD,
    broad_window_seconds: int = PLAN_BROAD_WAKE_WINDOW_SECONDS,
    broad_similarity_threshold: float = PLAN_BROAD_PURPOSE_SIMILARITY_THRESHOLD,
) -> bool:
    delta_seconds = abs(
        (
            parse_plan_time(existing_scheduled_for)
            - parse_plan_time(candidate_scheduled_for)
        ).total_seconds()
    )
    if delta_seconds <= max(0, int(exact_window_seconds)):
        return True
    similarity = plan_purpose_similarity(existing_purpose, candidate_purpose)
    if delta_seconds <= max(0, int(near_window_seconds)):
        return similarity >= max(0.0, min(1.0, float(near_similarity_threshold)))
    if delta_seconds <= max(0, int(broad_window_seconds)):
        return similarity >= max(0.0, min(1.0, float(broad_similarity_threshold)))
    return False


def merge_state(current: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = {**STATE_DEFAULTS, **(current or {})}
    for key, value in (updates or {}).items():
        if key not in STATE_DEFAULTS:
            continue
        if key in STATE_FLOAT_FIELDS:
            merged[key] = max(0.0, min(1.0, float(value)))
        elif key == "mood":
            merged[key] = str(value or "neutral").strip()[:80] or "neutral"
        else:
            merged[key] = str(value or "").strip()[:1000]
    return merged


def merge_preferences(
    current: dict[str, Any],
    updates: dict[str, Any],
) -> dict[str, Any]:
    merged = {**PREFERENCE_DEFAULTS, **(current or {})}
    if "overall_proactivity" in updates:
        value = str(updates["overall_proactivity"] or "").strip().lower()
        if value not in {"low", "medium", "high"}:
            raise ValueError("overall_proactivity must be low, medium, or high")
        merged["overall_proactivity"] = value
    for key in (
        "suggested_min_interval_seconds",
        "suggested_max_interval_seconds",
    ):
        if key in updates:
            merged[key] = max(0, int(updates[key]))
    if "allow_range_override" in updates:
        merged["allow_range_override"] = bool(updates["allow_range_override"])
    for key in (
        "quiet_hours_enabled",
        "allow_urgent_override",
        "allow_self_sharing",
    ):
        if key in updates:
            merged[key] = bool(updates[key])
    for key in ("quiet_hours_start", "quiet_hours_end"):
        if key not in updates:
            continue
        value = str(updates[key] or "").strip()
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", value)
        if not match:
            raise ValueError(f"{key} must use HH:MM")
        hour = int(match.group(1))
        minute = int(match.group(2))
        if hour > 23 or minute > 59:
            raise ValueError(f"{key} must use a valid 24-hour time")
        merged[key] = f"{hour:02d}:{minute:02d}"
    if "no_response_strategy" in updates:
        value = str(updates["no_response_strategy"] or "").strip().lower()
        if value not in {
            "follow_persona",
            "reduce_contact",
            "wait_until_user_returns",
        }:
            raise ValueError(
                "no_response_strategy must be follow_persona, "
                "reduce_contact, or wait_until_user_returns"
            )
        merged["no_response_strategy"] = value
    if (
        merged["suggested_max_interval_seconds"]
        < merged["suggested_min_interval_seconds"]
    ):
        raise ValueError("suggested max interval cannot be shorter than min interval")
    return merged


def trim_timeline_events(
    events: list[dict[str, Any]],
    *,
    limit: int = 40,
    retention_seconds: int = 0,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    retained = list(events or [])
    if int(retention_seconds) > 0:
        cutoff = (now or utc_now()).astimezone(timezone.utc).timestamp() - int(
            retention_seconds
        )
        filtered: list[dict[str, Any]] = []
        for event in retained:
            occurred_at = str(event.get("occurred_at") or "").strip()
            if not occurred_at:
                filtered.append(event)
                continue
            try:
                if parse_plan_time(occurred_at).timestamp() >= cutoff:
                    filtered.append(event)
            except (TypeError, ValueError):
                filtered.append(event)
        retained = filtered
    return retained[-max(1, int(limit)) :]


def append_timeline_event(
    record: dict[str, Any],
    event: dict[str, Any],
    *,
    limit: int = 40,
    retention_seconds: int = 0,
    now: datetime | None = None,
) -> bool:
    events = trim_timeline_events(
        list(record.get("recent_events") or []),
        limit=limit,
        retention_seconds=retention_seconds,
        now=now,
    )
    dedupe_key = str(event.get("dedupe_key") or "").strip()
    if dedupe_key and any(
        str(item.get("dedupe_key") or "") == dedupe_key for item in events
    ):
        return False
    events.append(event)
    record["recent_events"] = trim_timeline_events(
        events,
        limit=limit,
        retention_seconds=retention_seconds,
        now=now,
    )
    record["updated_at"] = utc_iso()
    return True


def find_equivalent_plan(
    plans: list[dict[str, Any]],
    purpose: str,
    scheduled_for: str | datetime,
    **equivalence_options: Any,
) -> dict[str, Any] | None:
    for plan in plans:
        if plans_are_equivalent(
            str(plan.get("purpose") or ""),
            str(plan.get("scheduled_for") or ""),
            purpose,
            scheduled_for,
            **equivalence_options,
        ):
            return plan
    return None
