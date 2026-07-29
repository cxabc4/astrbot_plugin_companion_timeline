import importlib
import json
import sys
import types
import unittest
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _identity_decorator(*_args, **_kwargs):
    def decorator(value):
        return value

    return decorator


def _command_group(*args, **_kwargs):
    def decorator(value):
        value.__command_group_name__ = args[0]
        value.command = _identity_decorator
        return value

    return decorator


class _Filter:
    on_llm_request = staticmethod(_identity_decorator)
    on_agent_done = staticmethod(_identity_decorator)
    llm_tool = staticmethod(_identity_decorator)
    command = staticmethod(_identity_decorator)
    command_group = staticmethod(_command_group)


class _Logger:
    def info(self, *_args, **_kwargs):
        return None


class _Star:
    def __init__(self, context):
        self.context = context
        self._kv = {}

    async def get_kv_data(self, key, default=None):
        return self._kv.get(key, default)

    async def put_kv_data(self, key, value):
        self._kv[key] = value


def _register(*_args, **_kwargs):
    return _identity_decorator()


class _TextPart:
    def __init__(self, text):
        self.text = text
        self.is_temp = False

    def mark_as_temp(self):
        self.is_temp = True
        return self


class _ProviderRequest:
    def __init__(self):
        self.system_prompt = "persona"
        self.extra_user_content_parts = []


class _LLMResponse:
    def __init__(self, completion_text=""):
        self.completion_text = completion_text


class _Event:
    def __init__(self, session="qq:friend:1", message="hello", extras=None):
        self.session = session
        self.unified_msg_origin = session
        self.message_str = message
        self.message_obj = types.SimpleNamespace(
            message_id=uuid.uuid4().hex,
            sender=types.SimpleNamespace(user_id="1"),
        )
        self._extras = dict(extras or {})

    def get_extra(self, key=None, default=None):
        if key is None:
            return self._extras
        return self._extras.get(key, default)

    def set_extra(self, key, value):
        self._extras[key] = value

    def get_sender_id(self):
        return "1"

    def plain_result(self, text):
        return text


@dataclass
class _CronJob:
    job_id: str
    name: str
    payload: dict
    description: str = ""
    enabled: bool = True
    status: str = "scheduled"
    next_run_time: datetime | None = None
    run_once: bool = True


@dataclass
class _CronManager:
    jobs: list[_CronJob] = field(default_factory=list)

    async def add_active_job(
        self,
        *,
        name,
        cron_expression,
        payload,
        description,
        timezone,
        enabled,
        persistent,
        run_once,
        run_at,
    ):
        payload = {**payload, "run_at": run_at.isoformat()}
        job = _CronJob(
            job_id=uuid.uuid4().hex,
            name=name,
            payload=payload,
            description=description,
            enabled=enabled,
            next_run_time=run_at,
            run_once=run_once,
        )
        self.jobs.append(job)
        return job

    async def list_jobs(self, job_type=None):
        return list(self.jobs)

    async def update_job(self, job_id, **kwargs):
        for job in self.jobs:
            if job.job_id != job_id:
                continue
            for key, value in kwargs.items():
                setattr(job, key, value)
            return job
        return None

    async def delete_job(self, job_id):
        self.jobs = [job for job in self.jobs if job.job_id != job_id]


class _Context:
    def __init__(self):
        self.cron_manager = _CronManager()


def _install_astrbot_stubs():
    modules = {
        "astrbot": types.ModuleType("astrbot"),
        "astrbot.api": types.ModuleType("astrbot.api"),
        "astrbot.api.event": types.ModuleType("astrbot.api.event"),
        "astrbot.api.provider": types.ModuleType("astrbot.api.provider"),
        "astrbot.api.star": types.ModuleType("astrbot.api.star"),
        "astrbot.core": types.ModuleType("astrbot.core"),
        "astrbot.core.agent": types.ModuleType("astrbot.core.agent"),
        "astrbot.core.agent.message": types.ModuleType(
            "astrbot.core.agent.message"
        ),
    }
    modules["astrbot.api"].logger = _Logger()
    modules["astrbot.api.event"].AstrMessageEvent = _Event
    modules["astrbot.api.event"].filter = _Filter()
    modules["astrbot.api.provider"].LLMResponse = _LLMResponse
    modules["astrbot.api.provider"].ProviderRequest = _ProviderRequest
    modules["astrbot.api.star"].Context = _Context
    modules["astrbot.api.star"].Star = _Star
    modules["astrbot.api.star"].register = _register
    modules["astrbot.core.agent.message"].TextPart = _TextPart
    sys.modules.update(modules)


_install_astrbot_stubs()
plugin_module = importlib.import_module("astrbot_plugin_companion_timeline.main")
CompanionTimelinePlugin = plugin_module.CompanionTimelinePlugin


class PluginStubTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.context = _Context()
        self.plugin = CompanionTimelinePlugin(self.context, {"enabled": True})
        self.event = _Event()

    async def test_nested_webui_config_auto_starts_and_injects_preferences(self):
        plugin = CompanionTimelinePlugin(
            _Context(),
            {
                "general": {
                    "enabled": True,
                    "auto_start_on_message": True,
                    "initial_wake_delay_minutes": 15,
                    "initial_wake_priority": 72,
                },
                "communication": {
                    "overall_proactivity": "high",
                    "suggested_min_interval_minutes": 20,
                    "suggested_max_interval_minutes": 90,
                    "allow_range_override": False,
                    "quiet_hours_enabled": True,
                    "quiet_hours_start": "22:30",
                    "quiet_hours_end": "07:15",
                    "allow_urgent_override": True,
                    "allow_self_sharing": False,
                    "no_response_strategy": "reduce_contact",
                },
            },
        )
        event = _Event()
        request = _ProviderRequest()
        before = datetime.now(timezone.utc)

        await plugin.inject_companion_facts(event, request)

        self.assertEqual(1, len(plugin.context.cron_manager.jobs))
        job = plugin.context.cron_manager.jobs[0]
        self.assertEqual(72, job.payload["priority"])
        delay = (job.next_run_time - before).total_seconds()
        self.assertGreaterEqual(delay, 14 * 60)
        self.assertLessEqual(delay, 16 * 60)
        self.assertTrue(request.extra_user_content_parts[0].is_temp)
        facts = request.extra_user_content_parts[0].text
        self.assertIn('"overall_proactivity":"high"', facts)
        self.assertIn('"quiet_hours_start":"22:30"', facts)
        self.assertIn('"no_response_strategy":"reduce_contact"', facts)

    async def test_max_open_plan_limit_is_enforced(self):
        plugin = CompanionTimelinePlugin(
            _Context(),
            {
                "general": {
                    "enabled": True,
                    "auto_start_on_message": False,
                },
                "planning": {
                    "max_open_plans": 1,
                    "dedupe_enabled": False,
                },
            },
        )
        event = _Event()
        first = await plugin.companion_schedule_plan(
            event,
            (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            "first plan",
        )
        second = await plugin.companion_schedule_plan(
            event,
            (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
            "second plan",
        )

        self.assertEqual("created", json.loads(first)["status"])
        self.assertEqual(
            "error: configured maximum number of open plans reached",
            second,
        )

    async def test_message_recording_can_be_disabled_in_webui_config(self):
        plugin = CompanionTimelinePlugin(
            _Context(),
            {
                "general": {
                    "enabled": True,
                    "auto_start_on_message": False,
                },
                "storage": {
                    "record_user_messages": False,
                    "record_assistant_messages": False,
                    "record_silent_wake_decisions": False,
                },
            },
        )
        event = _Event()
        request = _ProviderRequest()

        await plugin.inject_companion_facts(event, request)
        await plugin.record_agent_result(
            event,
            None,
            _LLMResponse("assistant reply"),
        )

        self.assertNotIn(plugin._data_key(event.session), plugin._kv)

    def test_visual_config_schema_has_expected_sections(self):
        schema_path = Path(__file__).with_name("_conf_schema.json")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

        self.assertEqual(
            {"general", "communication", "planning", "storage"},
            set(schema),
        )
        self.assertTrue(
            schema["general"]["items"]["auto_start_on_message"]["default"]
        )
        self.assertIn(
            "quiet_hours_start",
            schema["communication"]["items"],
        )
        self.assertIn("max_open_plans", schema["planning"]["items"])
        self.assertIn(
            "record_user_messages",
            schema["storage"]["items"],
        )

    def test_command_group_uses_author_namespace(self):
        self.assertEqual(
            "f0meowmeow_timeline",
            CompanionTimelinePlugin.companion_timeline.__command_group_name__,
        )

    async def test_schedule_reuses_equivalent_astrbot_cron_job(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        first = json.loads(
            await self.plugin.companion_schedule_plan(
                self.event,
                scheduled.isoformat(),
                "晚上看看用户今天过得怎么样。",
                60,
            )
        )
        second = json.loads(
            await self.plugin.companion_schedule_plan(
                self.event,
                scheduled.isoformat(),
                "到晚上再关心一下用户今天过得如何。",
                80,
            )
        )

        self.assertEqual("created", first["status"])
        self.assertEqual("reused", second["status"])
        self.assertEqual(first["plan_id"], second["plan_id"])
        self.assertEqual(1, len(self.context.cron_manager.jobs))
        self.assertEqual(
            80,
            self.context.cron_manager.jobs[0].payload["priority"],
        )

    async def test_llm_request_contains_state_and_all_open_plans(self):
        scheduled = datetime.now(timezone.utc) + timedelta(hours=2)
        created = json.loads(
            await self.plugin.companion_schedule_plan(
                self.event,
                scheduled.isoformat(),
                "稍后重新读取事实并思考。",
                50,
            )
        )
        request = _ProviderRequest()

        await self.plugin.inject_companion_facts(self.event, request)

        self.assertIn("Companion Timeline", request.system_prompt)
        self.assertEqual(1, len(request.extra_user_content_parts))
        facts_text = request.extra_user_content_parts[0].text
        self.assertIn(created["plan_id"], facts_text)
        self.assertIn('"companion_state"', facts_text)
        self.assertIn('"open_future_plans"', facts_text)

    async def test_cron_wake_without_send_is_recorded_as_silent(self):
        cron_event = _Event(
            message="scheduled wake",
            extras={
                "cron_job": {
                    "id": "job-1",
                    "name": "wake",
                    "run_at": (
                        datetime.now(timezone.utc) + timedelta(minutes=1)
                    ).isoformat(),
                },
                "cron_payload": {
                    "companion_timeline_plugin": "companion_timeline",
                    "purpose": "reconsider",
                },
            },
        )
        request = _ProviderRequest()
        await self.plugin.inject_companion_facts(cron_event, request)
        await self.plugin.record_agent_result(
            cron_event,
            None,
            _LLMResponse("决定暂时不打扰，并安排下一次观察。"),
        )

        session_key = self.plugin._data_key(cron_event.session)
        events = self.plugin._kv[session_key]["recent_events"]
        self.assertEqual("silent_wake_decision", events[-1]["event_type"])
        self.assertFalse(
            cron_event.get_extra(
                "_send_message_to_user_current_session_plain_texts",
                [],
            )
        )


if __name__ == "__main__":
    unittest.main()
