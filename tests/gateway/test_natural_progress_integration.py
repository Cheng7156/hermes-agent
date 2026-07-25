import importlib
import sys
import time
import types
from types import SimpleNamespace

import pytest
import yaml

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import SessionSource


class CaptureAdapter(BasePlatformAdapter):
    def __init__(self, platform=Platform.DISCORD):
        super().__init__(PlatformConfig(enabled=True, token="***"), platform)
        self.sent = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(
            {
                "chat_id": chat_id,
                "content": content,
                "reply_to": reply_to,
                "metadata": metadata,
            }
        )
        return SendResult(success=True, message_id=f"progress-{len(self.sent)}")

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


class SlowToolAgent:
    def __init__(self, **kwargs):
        self.tools = []
        self.session_id = kwargs.get("session_id")
        self.model = kwargs.get("model", "")
        self.provider = kwargs.get("provider", "")
        self.base_url = kwargs.get("base_url", "")
        self.api_key = kwargs.get("api_key", "")
        self.api_mode = kwargs.get("api_mode", "chat_completions")
        self.max_iterations = kwargs.get("max_iterations", 20)
        self.context_compressor = SimpleNamespace(configure_relay_group=lambda **_: None)
        self.tool_progress_callback = kwargs.get("tool_progress_callback")

    def _current_main_runtime(self):
        return {
            "model": self.model,
            "provider": self.provider,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "api_mode": self.api_mode,
        }

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        callback = self.tool_progress_callback
        if callback:
            callback(
                "tool.started",
                "video_download",
                "download selected video",
                {},
            )
        time.sleep(0.12)
        if callback:
            callback(
                "tool.completed",
                "video_download",
                None,
                None,
                duration=0.12,
                is_error=False,
                result="ok",
            )
        time.sleep(0.05)
        return {
            "final_response": "video ready",
            "messages": [],
            "api_calls": 1,
        }


def _make_runner(adapter):
    gateway_run = importlib.import_module("gateway.run")
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = None
    runner._running_agents = {}
    runner._session_run_generation = {}
    runner.session_store = SimpleNamespace(_entries={}, _save=lambda: None)
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(
        thread_sessions_per_user=False,
        group_sessions_per_user=False,
        stt_enabled=False,
        streaming=StreamingConfig(),
    )
    return runner


@pytest.mark.asyncio
async def test_gateway_natural_mode_sends_model_written_initial_progress(
    monkeypatch,
    tmp_path,
):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "gateway_initial_notify_delay": 0.06,
                    "gateway_progress_min_interval": 0.02,
                    "gateway_notify_interval": 0,
                },
                "display": {
                    "tool_progress": "off",
                    "interim_assistant_messages": True,
                    "long_running_notifications": "natural",
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)

    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = SlowToolAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    snapshots = []

    async def generate(snapshot, *, main_runtime=None):
        snapshots.append((snapshot, main_runtime))
        return "我已经找到视频来源，正在下载处理。"

    monkeypatch.setattr(
        "gateway.progress_reporting.generate_progress_message",
        generate,
    )

    adapter = CaptureAdapter()
    runner = _make_runner(adapter)
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(
        gateway_run,
        "_resolve_runtime_agent_kwargs",
        lambda: {
            "provider": "zai",
            "model": "glm-5-turbo",
            "api_key": "***",
        },
    )

    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="dm-progress",
        chat_type="dm",
    )
    session_key = "agent:main:discord:dm:dm-progress"
    runner._running_agents[session_key] = gateway_run._AGENT_PENDING_SENTINEL

    result = await runner._run_agent(
        message="把这个视频链接里的视频发给我",
        context_prompt="",
        history=[],
        source=source,
        session_id="sess-natural-progress",
        session_key=session_key,
    )

    assert result["final_response"] == "video ready"
    assert [item["content"] for item in adapter.sent] == [
        "我已经找到视频来源，正在下载处理。"
    ]
    snapshot, runtime = snapshots[0]
    assert snapshot.reason == "initial"
    assert snapshot.current_tool == {
        "tool": "video_download",
        "preview": "download selected video",
    }
    assert runtime["provider"] == "zai"
    assert adapter.sent[0]["metadata"]["non_conversational"] is True


@pytest.mark.asyncio
async def test_gateway_suppresses_natural_progress_for_ambient_relay_turns(
    monkeypatch,
    tmp_path,
):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "gateway_initial_notify_delay": 0.02,
                    "gateway_notify_interval": 0,
                },
                "display": {
                    "tool_progress": "off",
                    "long_running_notifications": "natural",
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = SlowToolAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    generated = []

    async def generate(snapshot, *, main_runtime=None):
        generated.append(snapshot)
        return "这条消息不应该发送。"

    monkeypatch.setattr(
        "gateway.progress_reporting.generate_progress_message",
        generate,
    )

    adapter = CaptureAdapter(platform=Platform.RELAY)
    runner = _make_runner(adapter)
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(
        gateway_run,
        "_resolve_runtime_agent_kwargs",
        lambda: {"provider": "zai", "api_key": "***"},
    )

    source = SessionSource(
        platform=Platform.RELAY,
        chat_id="relay-group",
        chat_type="group",
        relay_trigger_kind="ambient",
    )
    session_key = "agent:main:relay:group:relay-group"
    runner._running_agents[session_key] = gateway_run._AGENT_PENDING_SENTINEL

    result = await runner._run_agent(
        message="群聊中的普通旁观消息",
        context_prompt="",
        history=[],
        source=source,
        session_id="sess-ambient-progress",
        session_key=session_key,
    )

    assert result["final_response"] == "video ready"
    assert generated == []
    assert adapter.sent == []
