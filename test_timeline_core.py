import unittest
from datetime import datetime, timedelta, timezone

from astrbot_plugin_companion_timeline.timeline_core import (
    append_timeline_event,
    find_equivalent_plan,
    merge_preferences,
    merge_state,
    plans_are_equivalent,
    trim_timeline_events,
)


class TimelineCoreTests(unittest.TestCase):
    def test_same_wake_time_is_equivalent_after_rewording(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        self.assertTrue(
            plans_are_equivalent(
                "傍晚下班后看看用户今天过得怎么样。",
                scheduled,
                "下班时间再关心一下用户今天的状态。",
                scheduled,
            )
        )

    def test_similar_nearby_plan_is_equivalent(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        self.assertTrue(
            plans_are_equivalent(
                "傍晚放学下班时间，一天中最活跃的时段。如果用户下班了可以好好聊聊天，问问今天工作怎么样。",
                scheduled,
                "傍晚下班时间，如果用户还在忙可以问问情况，如果收工了可以好好聊聊今天的事。",
                scheduled - timedelta(minutes=90),
            )
        )

    def test_high_similarity_plan_is_reused_across_broad_same_day_window(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=6)
        self.assertTrue(
            plans_are_equivalent(
                "晚上时段，如果傍晚没有互动，可以看看用户的状态，适合更贴近内心的聊天。",
                scheduled,
                "晚上时段，如果傍晚没有聊过，可以关心一下用户的状态，适合更贴近内心的对话。",
                scheduled - timedelta(hours=4),
            )
        )

    def test_distinct_nearby_plan_is_not_equivalent(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        self.assertFalse(
            plans_are_equivalent(
                "确认用户是否已经到家。",
                scheduled,
                "查看明天的天气，再决定是否提醒用户带伞。",
                scheduled + timedelta(minutes=20),
            )
        )

    def test_dedupe_windows_and_thresholds_are_configurable(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        self.assertFalse(
            plans_are_equivalent(
                "check weather",
                scheduled,
                "share a story",
                scheduled + timedelta(minutes=30),
                exact_window_seconds=0,
                near_window_seconds=60 * 60,
                near_similarity_threshold=1.0,
                broad_window_seconds=0,
                broad_similarity_threshold=1.0,
            )
        )

    def test_find_equivalent_plan_returns_existing_id(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        existing = {
            "id": "plan-1",
            "purpose": "晚上看看用户今天过得怎么样。",
            "scheduled_for": scheduled.isoformat(),
        }
        found = find_equivalent_plan(
            [existing],
            "到晚上再关心一下用户今天过得如何。",
            scheduled,
        )
        self.assertEqual("plan-1", found["id"])

    def test_state_and_preference_validation(self):
        state = merge_state({}, {"energy": 2, "mood": "happy"})
        self.assertEqual(1.0, state["energy"])
        self.assertEqual("happy", state["mood"])
        preference = merge_preferences(
            {},
            {
                "overall_proactivity": "high",
                "suggested_min_interval_seconds": 1800,
                "suggested_max_interval_seconds": 7200,
                "allow_range_override": False,
            },
        )
        self.assertEqual("high", preference["overall_proactivity"])
        self.assertFalse(preference["allow_range_override"])

    def test_extended_communication_preferences_are_validated(self):
        preference = merge_preferences(
            {},
            {
                "quiet_hours_enabled": True,
                "quiet_hours_start": "7:05",
                "quiet_hours_end": "23:30",
                "allow_urgent_override": False,
                "allow_self_sharing": False,
                "no_response_strategy": "reduce_contact",
            },
        )
        self.assertEqual("07:05", preference["quiet_hours_start"])
        self.assertEqual("23:30", preference["quiet_hours_end"])
        self.assertFalse(preference["allow_urgent_override"])
        self.assertFalse(preference["allow_self_sharing"])
        self.assertEqual("reduce_contact", preference["no_response_strategy"])
        with self.assertRaises(ValueError):
            merge_preferences({}, {"quiet_hours_start": "25:00"})

    def test_event_dedupe_and_limit(self):
        record = {}
        self.assertTrue(
            append_timeline_event(
                record,
                {"dedupe_key": "same", "content": "first"},
                limit=2,
            )
        )
        self.assertFalse(
            append_timeline_event(
                record,
                {"dedupe_key": "same", "content": "duplicate"},
                limit=2,
            )
        )
        append_timeline_event(
            record,
            {"dedupe_key": "second", "content": "second"},
            limit=2,
        )
        append_timeline_event(
            record,
            {"dedupe_key": "third", "content": "third"},
            limit=2,
        )
        self.assertEqual(
            ["second", "third"],
            [item["content"] for item in record["recent_events"]],
        )

    def test_event_retention_removes_expired_events(self):
        now = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)
        events = [
            {
                "content": "expired",
                "occurred_at": (now - timedelta(days=2)).isoformat(),
            },
            {
                "content": "current",
                "occurred_at": (now - timedelta(hours=1)).isoformat(),
            },
        ]

        retained = trim_timeline_events(
            events,
            limit=10,
            retention_seconds=24 * 60 * 60,
            now=now,
        )

        self.assertEqual(["current"], [item["content"] for item in retained])


if __name__ == "__main__":
    unittest.main()
