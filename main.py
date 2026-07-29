from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, register
from astrbot.core.agent.message import TextPart

from .timeline_core import (
    PREFERENCE_DEFAULTS,
    STATE_DEFAULTS,
    append_timeline_event,
    find_equivalent_plan,
    merge_preferences,
    merge_state,
    parse_plan_time,
    trim_timeline_events,
    utc_iso,
    utc_now,
)


PLUGIN_NAME = "companion_timeline"
DATA_SCHEMA_VERSION = 2
INJECTION_EXTRA_KEY = "_companion_timeline_injected"
SESSION_EXTRA_KEY = "_companion_timeline_session"
_MISSING = object()


@register(
    PLUGIN_NAME,
    "F0Meowmeow",
    "连续时间线、动态交流倾向与 AstrBot Future Task 执行适配",
    "1.0.0",
)
class CompanionTimelinePlugin(Star):
    def __init__(self, context: Context, config: Any | None = None) -> None:
        super().__init__(context)
        self.config = config or {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._prompt = self._load_prompt()

    def _load_prompt(self) -> str:
        path = Path(__file__).parent / "prompts" / "companion_timeline_prompt.txt"
        return path.read_text(encoding="utf-8").strip()

    def _cfg(self, key: str, default: Any) -> Any:
        getter = getattr(self.config, "get", None)
        if callable(getter):
            return getter(key, default)
        return default

    def _cfg_in(
        self,
        section: str,
        key: str,
        default: Any,
        *,
        legacy_key: str | None = None,
    ) -> Any:
        section_value = self._cfg(section, {})
        getter = getattr(section_value, "get", None)
        if callable(getter):
            value = getter(key, _MISSING)
            if value is not _MISSING:
                return value
        return self._cfg(legacy_key or key, default)

    def _enabled(self) -> bool:
        return bool(self._cfg_in("general", "enabled", True))

    def _auto_start_on_message(self) -> bool:
        return bool(
            self._cfg_in(
                "general",
                "auto_start_on_message",
                True,
            )
        )

    def _initial_wake_delay_seconds(self) -> int:
        minutes = int(
            self._cfg_in(
                "general",
                "initial_wake_delay_minutes",
                30,
            )
        )
        return max(1, min(10080, minutes)) * 60

    def _initial_wake_priority(self) -> int:
        return max(
            0,
            min(
                100,
                int(
                    self._cfg_in(
                        "general",
                        "initial_wake_priority",
                        60,
                    )
                ),
            ),
        )

    def _event_limit(self) -> int:
        return max(
            5,
            min(
                200,
                int(
                    self._cfg_in(
                        "storage",
                        "recent_event_limit",
                        40,
                    )
                ),
            ),
        )

    def _event_retention_seconds(self) -> int:
        days = int(
            self._cfg_in(
                "storage",
                "event_retention_days",
                30,
            )
        )
        return max(1, min(3650, days)) * 24 * 60 * 60

    def _event_content_limit(self) -> int:
        return max(
            200,
            min(
                12000,
                int(
                    self._cfg_in(
                        "storage",
                        "event_content_limit",
                        6000,
                    )
                ),
            ),
        )

    def _record_user_messages(self) -> bool:
        return bool(
            self._cfg_in(
                "storage",
                "record_user_messages",
                True,
            )
        )

    def _record_assistant_messages(self) -> bool:
        return bool(
            self._cfg_in(
                "storage",
                "record_assistant_messages",
                True,
            )
        )

    def _record_silent_wake_decisions(self) -> bool:
        return bool(
            self._cfg_in(
                "storage",
                "record_silent_wake_decisions",
                True,
            )
        )

    def _inject_recent_events(self) -> bool:
        return bool(
            self._cfg_in(
                "storage",
                "inject_recent_events",
                True,
            )
        )

    def _max_open_plans(self) -> int:
        return max(
            1,
            min(
                50,
                int(
                    self._cfg_in(
                        "planning",
                        "max_open_plans",
                        8,
                    )
                ),
            ),
        )

    def _max_plan_horizon(self) -> timedelta:
        days = int(
            self._cfg_in(
                "planning",
                "max_plan_horizon_days",
                365,
            )
        )
        return timedelta(days=max(1, min(3650, days)))

    def _dedupe_enabled(self) -> bool:
        return bool(
            self._cfg_in(
                "planning",
                "dedupe_enabled",
                True,
            )
        )

    def _dedupe_options(self) -> dict[str, Any]:
        exact_minutes = float(
            self._cfg_in(
                "planning",
                "dedupe_exact_window_minutes",
                1,
            )
        )
        near_hours = float(
            self._cfg_in(
                "planning",
                "dedupe_near_window_hours",
                3,
            )
        )
        broad_hours = float(
            self._cfg_in(
                "planning",
                "dedupe_broad_window_hours",
                12,
            )
        )
        near_percent = int(
            self._cfg_in(
                "planning",
                "dedupe_near_similarity_percent",
                50,
            )
        )
        broad_percent = int(
            self._cfg_in(
                "planning",
                "dedupe_broad_similarity_percent",
                68,
            )
        )
        return {
            "exact_window_seconds": max(0, exact_minutes) * 60,
            "near_window_seconds": max(0, near_hours) * 60 * 60,
            "near_similarity_threshold": max(0, min(100, near_percent)) / 100,
            "broad_window_seconds": max(0, broad_hours) * 60 * 60,
            "broad_similarity_threshold": (
                max(0, min(100, broad_percent)) / 100
            ),
        }

    def _default_preferences(self) -> dict[str, Any]:
        return {
            **PREFERENCE_DEFAULTS,
            "overall_proactivity": str(
                self._cfg_in(
                    "communication",
                    "overall_proactivity",
                    "medium",
                )
            ).lower(),
            "suggested_min_interval_seconds": max(
                0,
                int(
                    self._cfg_in(
                        "communication",
                        "suggested_min_interval_minutes",
                        30,
                    )
                )
                * 60,
            ),
            "suggested_max_interval_seconds": max(
                0,
                int(
                    self._cfg_in(
                        "communication",
                        "suggested_max_interval_minutes",
                        120,
                    )
                )
                * 60,
            ),
            "allow_range_override": bool(
                self._cfg_in(
                    "communication",
                    "allow_range_override",
                    True,
                )
            ),
            "quiet_hours_enabled": bool(
                self._cfg_in(
                    "communication",
                    "quiet_hours_enabled",
                    False,
                )
            ),
            "quiet_hours_start": str(
                self._cfg_in(
                    "communication",
                    "quiet_hours_start",
                    "23:00",
                )
            ),
            "quiet_hours_end": str(
                self._cfg_in(
                    "communication",
                    "quiet_hours_end",
                    "08:00",
                )
            ),
            "allow_urgent_override": bool(
                self._cfg_in(
                    "communication",
                    "allow_urgent_override",
                    True,
                )
            ),
            "allow_self_sharing": bool(
                self._cfg_in(
                    "communication",
                    "allow_self_sharing",
                    True,
                )
            ),
            "no_response_strategy": str(
                self._cfg_in(
                    "communication",
                    "no_response_strategy",
                    "follow_persona",
                )
            ).lower(),
        }

    def _validated_default_preferences(self) -> dict[str, Any]:
        preferences = self._default_preferences()
        if preferences["overall_proactivity"] not in {"low", "medium", "high"}:
            preferences["overall_proactivity"] = "medium"
        if preferences["no_response_strategy"] not in {
            "follow_persona",
            "reduce_contact",
            "wait_until_user_returns",
        }:
            preferences["no_response_strategy"] = "follow_persona"
        preferences["suggested_max_interval_seconds"] = max(
            preferences["suggested_min_interval_seconds"],
            preferences["suggested_max_interval_seconds"],
        )
        try:
            return merge_preferences(PREFERENCE_DEFAULTS, preferences)
        except ValueError as exc:
            logger.warning(
                "Invalid Companion Timeline communication preference: %s",
                exc,
            )
            preferences["quiet_hours_start"] = "23:00"
            preferences["quiet_hours_end"] = "08:00"
            return merge_preferences(PREFERENCE_DEFAULTS, preferences)

    @staticmethod
    def _session_key(event: AstrMessageEvent) -> str:
        session = getattr(event, "session", None)
        if session:
            return str(session)
        return str(getattr(event, "unified_msg_origin", "") or "")

    @staticmethod
    def _sender_id(event: AstrMessageEvent) -> str:
        getter = getattr(event, "get_sender_id", None)
        if callable(getter):
            return str(getter() or "")
        sender = getattr(getattr(event, "message_obj", None), "sender", None)
        return str(getattr(sender, "user_id", "") or "")

    @staticmethod
    def _message_id(event: AstrMessageEvent) -> str:
        return str(getattr(getattr(event, "message_obj", None), "message_id", "") or "")

    @staticmethod
    def _tool_name(tool: Any) -> str:
        name = getattr(tool, "name", "")
        return str(name or "")

    def _lock_for(self, session: str) -> asyncio.Lock:
        lock = self._session_locks.get(session)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session] = lock
        return lock

    @staticmethod
    def _data_key(session: str) -> str:
        digest = hashlib.sha256(session.encode("utf-8")).hexdigest()[:32]
        return f"timeline:{digest}"

    async def _load_record(self, session: str) -> dict[str, Any]:
        value = await self.get_kv_data(self._data_key(session), None)
        record = dict(value) if isinstance(value, dict) else {}
        previous_schema_version = int(record.get("schema_version") or 1)
        record["schema_version"] = DATA_SCHEMA_VERSION
        record["session"] = session
        record["state"] = merge_state(record.get("state") or {}, {})
        if previous_schema_version < 2:
            legacy_preferences = dict(record.get("preferences") or {})
            preference_overrides = {
                key: value
                for key, value in legacy_preferences.items()
                if key in PREFERENCE_DEFAULTS
                and value != PREFERENCE_DEFAULTS[key]
            }
        else:
            preference_overrides = dict(
                record.get("preference_overrides") or {}
            )
        record["preference_overrides"] = preference_overrides
        record["preferences"] = merge_preferences(
            self._validated_default_preferences(),
            preference_overrides,
        )
        record["recent_events"] = trim_timeline_events(
            list(record.get("recent_events") or []),
            limit=self._event_limit(),
            retention_seconds=self._event_retention_seconds(),
        )
        record.setdefault("created_at", utc_iso())
        record["updated_at"] = utc_iso()
        return record

    async def _save_record(self, session: str, record: dict[str, Any]) -> None:
        record["updated_at"] = utc_iso()
        stored = dict(record)
        stored.pop("preferences", None)
        await self.put_kv_data(self._data_key(session), stored)

    async def _record_event(
        self,
        session: str,
        *,
        event_type: str,
        actor: str,
        content: str,
        dedupe_key: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        async with self._lock_for(session):
            record = await self._load_record(session)
            changed = append_timeline_event(
                record,
                {
                    "event_type": str(event_type or "message")[:80],
                    "actor": str(actor or "system")[:40],
                    "content": str(content or "")[
                        : self._event_content_limit()
                    ],
                    "metadata": metadata or {},
                    "occurred_at": utc_iso(),
                    "dedupe_key": str(dedupe_key or "")[:160],
                },
                limit=self._event_limit(),
                retention_seconds=self._event_retention_seconds(),
            )
            if changed:
                await self._save_record(session, record)

    @staticmethod
    def _job_payload(job: Any) -> dict[str, Any]:
        payload = getattr(job, "payload", None)
        return dict(payload) if isinstance(payload, dict) else {}

    @staticmethod
    def _job_id(job: Any) -> str:
        return str(getattr(job, "job_id", "") or "")

    async def _list_session_jobs(
        self,
        session: str,
        *,
        include_running: bool = True,
    ) -> list[dict[str, Any]]:
        jobs = await self.context.cron_manager.list_jobs("active_agent")
        result: list[dict[str, Any]] = []
        for job in jobs:
            payload = self._job_payload(job)
            if payload.get("companion_timeline_plugin") != PLUGIN_NAME:
                continue
            if str(payload.get("session") or "") != session:
                continue
            if not bool(getattr(job, "enabled", True)):
                continue
            status = str(getattr(job, "status", "scheduled") or "scheduled")
            if status in {"completed", "failed", "cancelled", "disabled"}:
                continue
            if status == "running" and not include_running:
                continue
            result.append(
                {
                    "id": self._job_id(job),
                    "purpose": str(
                        payload.get("purpose")
                        or getattr(job, "description", "")
                        or getattr(job, "name", "")
                    ),
                    "scheduled_for": str(
                        payload.get("run_at")
                        or getattr(job, "next_run_time", "")
                        or ""
                    ),
                    "priority": int(payload.get("priority", 50)),
                    "status": status,
                    "created_at": str(payload.get("created_at") or ""),
                }
            )
        result.sort(
            key=lambda item: (
                str(item.get("scheduled_for") or ""),
                -int(item.get("priority", 50)),
                str(item.get("id") or ""),
            )
        )
        return result

    async def _get_owned_job(self, session: str, plan_id: str) -> Any | None:
        jobs = await self.context.cron_manager.list_jobs("active_agent")
        for job in jobs:
            if self._job_id(job) != plan_id:
                continue
            payload = self._job_payload(job)
            if payload.get("companion_timeline_plugin") != PLUGIN_NAME:
                return None
            if str(payload.get("session") or "") != session:
                return None
            return job
        return None

    @staticmethod
    def _current_wake(event: AstrMessageEvent) -> dict[str, Any] | None:
        cron_job = event.get_extra("cron_job", {}) or {}
        cron_payload = event.get_extra("cron_payload", {}) or {}
        if cron_payload.get("companion_timeline_plugin") != PLUGIN_NAME:
            return None
        return {
            "id": str(cron_job.get("id") or ""),
            "name": str(cron_job.get("name") or ""),
            "purpose": str(
                cron_payload.get("purpose")
                or cron_job.get("description")
                or cron_job.get("note")
                or ""
            ),
            "scheduled_for": str(
                cron_job.get("run_at") or cron_payload.get("run_at") or ""
            ),
            "run_started_at": str(cron_job.get("run_started_at") or ""),
        }

    async def _ensure_bootstrap_plan(
        self,
        event: AstrMessageEvent,
        session: str,
    ) -> None:
        if not self._auto_start_on_message():
            return
        if await self._list_session_jobs(session, include_running=False):
            return
        await self.companion_schedule_plan(
            event,
            (
                utc_now()
                + timedelta(seconds=self._initial_wake_delay_seconds())
            ).isoformat(),
            (
                "首次时间线唤醒：重新读取当前事实、最近互动、陪伴状态和"
                "用户交流偏好，自主决定是否联系以及如何安排后续计划。"
            ),
            self._initial_wake_priority(),
        )

    async def _build_facts(
        self,
        event: AstrMessageEvent,
        session: str,
    ) -> dict[str, Any]:
        record = await self._load_record(session)
        current_wake = self._current_wake(event)
        open_plans = await self._list_session_jobs(session)
        if current_wake:
            open_plans = [
                item for item in open_plans if item["id"] != current_wake["id"]
            ]
        now = utc_now().astimezone()
        return {
            "schema_version": DATA_SCHEMA_VERSION,
            "current_time": now.isoformat(timespec="seconds"),
            "timezone": str(now.tzinfo or ""),
            "session": session,
            "current_wake_plan": current_wake,
            "companion_state": record["state"],
            "proactive_communication_preference": record["preferences"],
            "recent_timeline_events": (
                record["recent_events"] if self._inject_recent_events() else []
            ),
            "open_future_plans": open_plans,
            "runtime_preferences": {
                "automatic_start": self._auto_start_on_message(),
                "max_open_plans": self._max_open_plans(),
                "max_plan_horizon_days": int(
                    self._max_plan_horizon().total_seconds() // 86400
                ),
            },
            "execution_boundary": {
                "scheduler": "AstrBot CronJobManager",
                "program_decides_when_to_send": False,
                "ai_may_remain_silent_on_wake": True,
            },
        }

    @filter.on_llm_request()
    async def inject_companion_facts(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        if not self._enabled() or event.get_extra(INJECTION_EXTRA_KEY, False):
            return
        session = self._session_key(event)
        if not session:
            return
        event.set_extra(INJECTION_EXTRA_KEY, True)
        event.set_extra(SESSION_EXTRA_KEY, session)
        current_wake = self._current_wake(event)
        message = str(getattr(event, "message_str", "") or "").strip()
        if (
            message
            and current_wake is None
            and self._record_user_messages()
        ):
            message_id = self._message_id(event)
            await self._record_event(
                session,
                event_type="message",
                actor="user",
                content=message,
                dedupe_key=f"user:{message_id or hashlib.sha256(message.encode('utf-8')).hexdigest()}",
                metadata={"sender_id": self._sender_id(event)},
            )
        if message and current_wake is None:
            await self._ensure_bootstrap_plan(event, session)
        facts = await self._build_facts(event, session)
        req.system_prompt = f"{req.system_prompt}\n\n{self._prompt}".strip()
        facts_part = TextPart(
            text=(
                "[Companion Timeline Facts - read only]\n"
                + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
            )
        )
        mark_as_temp = getattr(facts_part, "mark_as_temp", None)
        if callable(mark_as_temp):
            facts_part = mark_as_temp()
        req.extra_user_content_parts.append(facts_part)

    @filter.on_agent_done()
    async def record_agent_result(
        self,
        event: AstrMessageEvent,
        _run_context: Any,
        response: LLMResponse,
    ) -> None:
        if not self._enabled():
            return
        session = str(event.get_extra(SESSION_EXTRA_KEY, "") or self._session_key(event))
        if not session:
            return
        sent_texts = event.get_extra(
            "_send_message_to_user_current_session_plain_texts",
            [],
        )
        if not isinstance(sent_texts, list):
            sent_texts = []
        if self._record_assistant_messages():
            for index, text in enumerate(sent_texts):
                clean = str(text or "").strip()
                if not clean:
                    continue
                await self._record_event(
                    session,
                    event_type="proactive_message",
                    actor="assistant",
                    content=clean,
                    dedupe_key=f"proactive:{self._message_id(event)}:{index}:{hashlib.sha256(clean.encode('utf-8')).hexdigest()}",
                )
        completion = str(getattr(response, "completion_text", "") or "").strip()
        if (
            self._record_assistant_messages()
            and self._current_wake(event) is None
            and completion
        ):
            await self._record_event(
                session,
                event_type="message",
                actor="assistant",
                content=completion,
                dedupe_key=f"assistant:{self._message_id(event)}:{hashlib.sha256(completion.encode('utf-8')).hexdigest()}",
            )
        elif (
            self._record_silent_wake_decisions()
            and self._current_wake(event) is not None
            and not sent_texts
            and completion
        ):
            await self._record_event(
                session,
                event_type="silent_wake_decision",
                actor="assistant",
                content=completion[:1000],
                dedupe_key=f"silent:{self._message_id(event)}:{hashlib.sha256(completion.encode('utf-8')).hexdigest()}",
            )

    @filter.llm_tool(name="companion_schedule_plan")
    async def companion_schedule_plan(
        self,
        event: AstrMessageEvent,
        scheduled_for: str,
        purpose: str,
        priority: int = 50,
    ) -> str:
        """创建真正新增的陪伴唤醒计划，底层由 AstrBot CronJobManager 执行。

        Args:
            scheduled_for(string): 带时区的 ISO 8601 绝对时间。
            purpose(string): 到时重新读取事实并思考的原因，不是预制消息。
            priority(number): 0-100 的计划优先级。
        """
        if not self._enabled():
            return "error: companion timeline is disabled"
        session = self._session_key(event)
        purpose = str(purpose or "").strip()
        if not session or not purpose:
            return "error: session and purpose are required"
        run_at = parse_plan_time(scheduled_for)
        now = utc_now()
        if run_at <= now + timedelta(seconds=5):
            return "error: scheduled_for must be in the future"
        if run_at > now + self._max_plan_horizon():
            return "error: scheduled_for exceeds configured plan horizon"
        priority = max(0, min(100, int(priority)))
        open_plans = await self._list_session_jobs(
            session,
            include_running=False,
        )
        equivalent = (
            find_equivalent_plan(
                open_plans,
                purpose,
                run_at,
                **self._dedupe_options(),
            )
            if self._dedupe_enabled()
            else None
        )
        if equivalent:
            job = await self._get_owned_job(session, str(equivalent["id"]))
            if job and priority > int(equivalent.get("priority", 0)):
                payload = self._job_payload(job)
                payload["priority"] = priority
                await self.context.cron_manager.update_job(
                    self._job_id(job),
                    payload=payload,
                )
                equivalent["priority"] = priority
            return json.dumps(
                {
                    "status": "reused",
                    "plan_id": equivalent["id"],
                    "scheduled_for": equivalent["scheduled_for"],
                    "purpose": equivalent["purpose"],
                    "reason": "equivalent open plan already exists",
                },
                ensure_ascii=False,
            )
        if len(open_plans) >= self._max_open_plans():
            return "error: configured maximum number of open plans reached"
        created_at = utc_iso()
        payload = {
            "session": session,
            "note": (
                "Companion Timeline wake. Re-read current facts and all open plans, "
                "then decide whether to contact the user, remain silent, or replan."
            ),
            "origin": "companion_timeline",
            "sender_id": self._sender_id(event),
            "companion_timeline_plugin": PLUGIN_NAME,
            "purpose": purpose[:1000],
            "priority": priority,
            "created_at": created_at,
        }
        job = await self.context.cron_manager.add_active_job(
            name=f"[Companion] {purpose[:80]}",
            cron_expression=None,
            payload=payload,
            description=purpose[:1000],
            timezone=None,
            enabled=True,
            persistent=True,
            run_once=True,
            run_at=run_at,
        )
        plan_id = self._job_id(job)
        await self._record_event(
            session,
            event_type="plan_created",
            actor="assistant",
            content=purpose,
            dedupe_key=f"plan-created:{plan_id}",
            metadata={
                "plan_id": plan_id,
                "scheduled_for": run_at.isoformat(timespec="seconds"),
                "priority": priority,
            },
        )
        return json.dumps(
            {
                "status": "created",
                "plan_id": plan_id,
                "scheduled_for": run_at.isoformat(timespec="seconds"),
                "purpose": purpose,
            },
            ensure_ascii=False,
        )

    @filter.llm_tool(name="companion_update_plan")
    async def companion_update_plan(
        self,
        event: AstrMessageEvent,
        plan_id: str,
        scheduled_for: str = "",
        purpose: str = "",
        priority: int = -1,
    ) -> str:
        """修改当前会话已有的陪伴计划，不创建重复计划。

        Args:
            plan_id(string): open_future_plans 中已有的计划 ID。
            scheduled_for(string): 新的 ISO 8601 时间；不修改时留空。
            purpose(string): 新目标；不修改时留空。
            priority(number): 新优先级；不修改时传 -1。
        """
        session = self._session_key(event)
        job = await self._get_owned_job(session, str(plan_id or "").strip())
        if job is None:
            return "error: plan not found in current companion timeline"
        payload = self._job_payload(job)
        old_purpose = str(
            payload.get("purpose")
            or getattr(job, "description", "")
            or getattr(job, "name", "")
        )
        new_purpose = str(purpose or "").strip() or old_purpose
        run_at = parse_plan_time(
            scheduled_for
            or payload.get("run_at")
            or getattr(job, "next_run_time", "")
        )
        now = utc_now()
        if run_at <= now + timedelta(seconds=5):
            return "error: scheduled_for must be in the future"
        if run_at > now + self._max_plan_horizon():
            return "error: scheduled_for exceeds configured plan horizon"
        new_priority = (
            max(0, min(100, int(priority)))
            if int(priority) >= 0
            else int(payload.get("priority", 50))
        )
        payload.update(
            {
                "purpose": new_purpose[:1000],
                "priority": new_priority,
                "run_at": run_at.isoformat(),
            }
        )
        updated = await self.context.cron_manager.update_job(
            self._job_id(job),
            name=f"[Companion] {new_purpose[:80]}",
            description=new_purpose[:1000],
            payload=payload,
        )
        if updated is None:
            return "error: AstrBot failed to update the plan"
        await self._record_event(
            session,
            event_type="plan_updated",
            actor="assistant",
            content=new_purpose,
            dedupe_key=f"plan-updated:{self._job_id(job)}:{utc_iso()}",
            metadata={
                "plan_id": self._job_id(job),
                "scheduled_for": run_at.isoformat(timespec="seconds"),
                "priority": new_priority,
            },
        )
        return json.dumps(
            {
                "status": "updated",
                "plan_id": self._job_id(job),
                "scheduled_for": run_at.isoformat(timespec="seconds"),
                "purpose": new_purpose,
                "priority": new_priority,
            },
            ensure_ascii=False,
        )

    @filter.llm_tool(name="companion_cancel_plan")
    async def companion_cancel_plan(
        self,
        event: AstrMessageEvent,
        plan_id: str,
        reason: str = "",
    ) -> str:
        """取消当前会话不再需要的陪伴计划。

        Args:
            plan_id(string): open_future_plans 中已有的计划 ID。
            reason(string): 取消原因。
        """
        session = self._session_key(event)
        plan_id = str(plan_id or "").strip()
        job = await self._get_owned_job(session, plan_id)
        if job is None:
            return "error: plan not found in current companion timeline"
        await self.context.cron_manager.delete_job(plan_id)
        await self._record_event(
            session,
            event_type="plan_cancelled",
            actor="assistant",
            content=str(reason or "plan no longer needed")[:1000],
            dedupe_key=f"plan-cancelled:{plan_id}",
            metadata={"plan_id": plan_id},
        )
        return json.dumps(
            {"status": "cancelled", "plan_id": plan_id},
            ensure_ascii=False,
        )

    @filter.llm_tool(name="companion_update_state")
    async def companion_update_state(
        self,
        event: AstrMessageEvent,
        updates: dict,
    ) -> str:
        """保存 AI 自己决定的当前陪伴状态，程序不推导状态。

        Args:
            updates(object): 可包含 mood、energy、attention、communication_drive、restraint、disturbance_concern、interaction_quality、relationship_warmth、state_note。
        """
        session = self._session_key(event)
        async with self._lock_for(session):
            record = await self._load_record(session)
            record["state"] = merge_state(record["state"], updates or {})
            await self._save_record(session, record)
        return json.dumps(record["state"], ensure_ascii=False)

    @filter.llm_tool(name="companion_set_preference")
    async def companion_set_preference(
        self,
        event: AstrMessageEvent,
        preference: dict,
    ) -> str:
        """仅在用户明确要求时修改当前会话的主动交流偏好。

        Args:
            preference(object): 可包含 overall_proactivity、suggested_min_interval_seconds、suggested_max_interval_seconds、allow_range_override。
        """
        session = self._session_key(event)
        async with self._lock_for(session):
            record = await self._load_record(session)
            effective_preferences = merge_preferences(
                record["preferences"],
                preference or {},
            )
            overrides = dict(record.get("preference_overrides") or {})
            for key in (preference or {}):
                if key in PREFERENCE_DEFAULTS:
                    overrides[key] = effective_preferences[key]
            record["preference_overrides"] = overrides
            record["preferences"] = effective_preferences
            await self._save_record(session, record)
        return json.dumps(record["preferences"], ensure_ascii=False)

    @filter.llm_tool(name="companion_list_plans")
    async def companion_list_plans(self, event: AstrMessageEvent) -> str:
        """列出当前会话全部未完成陪伴计划及 ID。"""
        plans = await self._list_session_jobs(self._session_key(event))
        return json.dumps(plans, ensure_ascii=False)

    @filter.command_group("f0meowmeow_timeline")
    def companion_timeline(self):
        """陪伴时间线命令组。"""

    @companion_timeline.command("status")
    async def companion_timeline_status(self, event: AstrMessageEvent):
        """查看当前会话的陪伴时间线状态。"""
        session = self._session_key(event)
        record = await self._load_record(session)
        plans = await self._list_session_jobs(session)
        state = record["state"]
        preference = record["preferences"]
        yield event.plain_result(
            "\n".join(
                [
                    f"陪伴时间线：{'开启' if self._enabled() else '关闭'}",
                    f"当前心情：{state['mood']}",
                    f"主动程度：{preference['overall_proactivity']}",
                    f"建议间隔：{preference['suggested_min_interval_seconds'] // 60}-"
                    f"{preference['suggested_max_interval_seconds'] // 60} 分钟",
                    f"允许特殊情况调整：{'是' if preference['allow_range_override'] else '否'}",
                    f"自动启动：{'是' if self._auto_start_on_message() else '否'}",
                    f"安静时段："
                    f"{preference['quiet_hours_start']}-{preference['quiet_hours_end']}"
                    if preference["quiet_hours_enabled"]
                    else "安静时段：未启用",
                    f"未完成计划：{len(plans)}/{self._max_open_plans()}",
                ]
            )
        )

    @companion_timeline.command("start")
    async def companion_timeline_start(self, event: AstrMessageEvent):
        """为当前会话创建一次中性的首次唤醒。"""
        result = await self.companion_schedule_plan(
            event,
            (
                utc_now()
                + timedelta(seconds=self._initial_wake_delay_seconds())
            ).isoformat(),
            "读取当前事实、对话、状态和用户偏好，自主决定下一步并安排后续时间线。",
            self._initial_wake_priority(),
        )
        yield event.plain_result(result)

    @companion_timeline.command("stop")
    async def companion_timeline_stop(self, event: AstrMessageEvent):
        """取消当前会话全部未完成陪伴计划。"""
        session = self._session_key(event)
        plans = await self._list_session_jobs(session)
        for plan in plans:
            await self.context.cron_manager.delete_job(str(plan["id"]))
        yield event.plain_result(f"已取消 {len(plans)} 个陪伴计划。")

    async def terminate(self) -> None:
        self._session_locks.clear()
        logger.info("Companion Timeline plugin terminated")
