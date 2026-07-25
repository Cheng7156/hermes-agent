import copy
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.conversation_loop import _maybe_build_request_projection
from agent.relay_context import current_relay_observation
from hermes_state import SessionDB


def _compressor() -> ContextCompressor:
    with patch(
        "agent.context_compressor.get_model_context_length",
        return_value=200_000,
    ):
        return ContextCompressor("test-model", quiet_mode=True)


def _tool_call(call_id: str, name: str, arguments: str = "{}") -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }],
    }


def _tool_result(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_projection_prunes_old_safe_result_without_mutating_transcript():
    compressor = _compressor()
    messages = [
        _tool_call("c1", "read_file", '{"path":"large.txt"}'),
        _tool_result("c1", "x" * 8_000),
        {"role": "assistant", "content": "I used the file."},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "new answer"},
    ]
    original = copy.deepcopy(messages)

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=2,
        protect_tail_tokens=1,
    )

    assert pruned == 1
    assert projected[1]["content"].startswith("[read_file] read large.txt")
    assert messages == original
    assert len(projected) == len(messages)
    assert projected[0]["tool_calls"][0]["id"] == "c1"
    assert projected[1]["tool_call_id"] == "c1"


def test_projection_preserves_unknown_and_side_effect_results_in_safe_mode():
    compressor = _compressor()
    write_output = "write-result-" + ("w" * 2_000)
    plugin_output = "plugin-result-" + ("p" * 2_000)
    messages = [
        _tool_call("w1", "write_file", '{"path":"out.txt","content":"ok"}'),
        _tool_result("w1", write_output),
        _tool_call("p1", "custom_plugin_tool"),
        _tool_result("p1", plugin_output),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=2,
        protect_tail_tokens=1,
        safe_tools_only=True,
    )

    assert pruned == 0
    assert projected[1]["content"] == write_output
    assert projected[3]["content"] == plugin_output


def test_projection_keeps_safe_tool_result_inside_protected_tail():
    compressor = _compressor()
    recent_output = "r" * 4_000
    messages = [
        {"role": "user", "content": "older"},
        {"role": "assistant", "content": "older answer"},
        _tool_call("c1", "read_file", '{"path":"recent.txt"}'),
        _tool_result("c1", recent_output),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=4,
        protect_tail_tokens=1,
    )

    assert pruned == 0
    assert projected[3]["content"] == recent_output


def test_projection_protects_entire_current_turn_beyond_tail_budget():
    compressor = _compressor()
    old_output = "o" * 4_000
    current_output = "c" * 4_000
    messages = [
        _tool_call("old", "read_file", '{"path":"old.txt"}'),
        _tool_result("old", old_output),
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "start a long current task"},
        _tool_call("current", "read_file", '{"path":"current.txt"}'),
        _tool_result("current", current_output),
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "steer"},
        {"role": "assistant", "content": "still working"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=2,
        protect_tail_tokens=1,
        protect_from_index=3,
    )

    assert pruned == 1
    assert projected[1]["content"].startswith("[read_file] read old.txt")
    assert projected[5]["content"] == current_output


def test_projection_invalid_current_turn_cursor_fails_safe():
    compressor = _compressor()
    old_output = "o" * 4_000
    messages = [
        _tool_call("old", "read_file", '{"path":"old.txt"}'),
        _tool_result("old", old_output),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=1,
        protect_tail_tokens=1,
        protect_from_index=99,
    )

    assert pruned == 0
    assert projected[1]["content"] == old_output


def test_projection_does_not_deduplicate_a_recent_full_result():
    compressor = _compressor()
    duplicate = "same-result-" + ("d" * 3_000)
    messages = [
        _tool_call("old", "read_file", '{"path":"same.txt"}'),
        _tool_result("old", duplicate),
        {"role": "assistant", "content": "old answer"},
        _tool_call("new", "read_file", '{"path":"same.txt"}'),
        _tool_result("new", duplicate),
        {"role": "assistant", "content": "current answer"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=3,
        protect_tail_tokens=1,
    )

    assert pruned == 1
    assert projected[1]["content"].startswith("[read_file] read same.txt")
    assert projected[4]["content"] == duplicate


def test_projection_can_include_unknown_tools_when_safe_mode_is_disabled():
    compressor = _compressor()
    messages = [
        _tool_call("p1", "custom_plugin_tool"),
        _tool_result("p1", "p" * 2_000),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]

    projected, pruned = compressor.build_request_projection(
        messages,
        protect_tail_count=2,
        protect_tail_tokens=1,
        safe_tools_only=False,
    )

    assert pruned == 1
    assert projected[1]["content"].startswith("[custom_plugin_tool]")


def _projection_agent(compressor, *, trigger_tokens: int = 1):
    return SimpleNamespace(
        _request_projection_enabled=True,
        _request_projection_trigger_tokens=trigger_tokens,
        _request_projection_protect_tail_messages=2,
        _request_projection_protect_tail_tokens=1,
        _request_projection_safe_tools_only=True,
        _request_projection_bounded_history_enabled=False,
        _request_projection_shadow_mode=False,
        _request_projection_history_tail_messages=4,
        _request_projection_history_tail_tokens=1,
        _request_projection_checkpoint_max_tokens=2_000,
        _request_projection_checkpoint_refresh_ratio=1.5,
        context_compressor=compressor,
        session_id="projection-test-session",
        tools=[],
    )


def _conversation_turns(count: int) -> list[dict]:
    messages = []
    for idx in range(count):
        messages.extend([
            {"role": "user", "content": f"question {idx}"},
            {"role": "assistant", "content": f"answer {idx}"},
        ])
    return messages


def _wait_for_checkpoint(db: SessionDB, session_id: str) -> dict:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        checkpoint = db.get_request_projection_checkpoint(session_id)
        if checkpoint:
            return checkpoint
        time.sleep(0.01)
    raise AssertionError("request projection checkpoint was not persisted")


def test_bounded_checkpoint_persists_and_projects_without_mutating_history(
    tmp_path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = _conversation_turns(6)
    original = copy.deepcopy(messages)
    generated = threading.Event()

    def summarize(turns, focus_topic=None):
        generated.set()
        return "checkpoint summary"

    monkeypatch.setattr(compressor, "_generate_summary", summarize)
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    assert generated.wait(2)
    checkpoint = _wait_for_checkpoint(db, "projection-session")

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=10,
    )

    assert checkpoint["covered_messages"] == 8
    assert stats["checkpoint_state"] == "ready"
    assert stats["omitted_messages"] == 8
    assert len(projected) == 4
    assert projected[0]["content"].startswith("question 4")
    assert "checkpoint summary" in projected[0]["content"]
    assert projected[-1] == messages[-1]
    assert messages == original
    db.close()


def test_bounded_projection_rejects_checkpoint_after_prefix_changes(
    tmp_path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = _conversation_turns(6)
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "checkpoint summary",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    _wait_for_checkpoint(db, "projection-session")
    messages[0]["content"] = "rewritten history"

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=10,
    )

    assert projected is messages
    assert stats["checkpoint_state"] == "prefix_changed"
    db.close()


def test_bounded_projection_uses_durable_anchors_without_rescanning_prefix(
    tmp_path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = _conversation_turns(6)
    for index, message in enumerate(messages, start=1):
        message["id"] = index
        message["session_id"] = "projection-session"
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "checkpoint summary",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    checkpoint = _wait_for_checkpoint(db, "projection-session")
    assert checkpoint["prefix_start_anchor"]
    assert checkpoint["prefix_end_anchor"]

    monkeypatch.setattr(
        "agent.context_compressor._message_prefix_fingerprint",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("durable checkpoint should not rescan its prefix")
        ),
    )
    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=10,
    )

    assert stats["checkpoint_state"] == "ready"
    assert len(projected) == 4
    db.close()


def test_bounded_projection_never_omits_current_turn(tmp_path, monkeypatch):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = _conversation_turns(6)
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "checkpoint summary",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    _wait_for_checkpoint(db, "projection-session")

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=6,
    )

    assert projected is messages
    assert stats["checkpoint_state"] == "current_turn_not_protected"
    db.close()


def test_bounded_projection_keeps_complete_tool_call_pairs(tmp_path, monkeypatch):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = [
        {"role": "user", "content": "old 0"},
        {"role": "assistant", "content": "done 0"},
        {"role": "user", "content": "old 1"},
        {"role": "assistant", "content": "done 1"},
        {"role": "user", "content": "task 2"},
        _tool_call("c2", "read_file"),
        _tool_result("c2", "result 2"),
        {"role": "assistant", "content": "done 2"},
        {"role": "user", "content": "task 3"},
        _tool_call("c3", "read_file"),
        _tool_result("c3", "result 3"),
        {"role": "assistant", "content": "done 3"},
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "latest answer"},
    ]
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "checkpoint summary",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=6,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    _wait_for_checkpoint(db, "projection-session")

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=6,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=12,
    )

    assert stats["checkpoint_state"] == "ready"
    call_ids = {
        tc["id"]
        for message in projected
        for tc in message.get("tool_calls") or []
    }
    result_ids = {
        message["tool_call_id"]
        for message in projected
        if message.get("role") == "tool"
    }
    assert call_ids == result_ids == {"c3"}
    db.close()


def test_bounded_projection_preserves_relay_identity_at_message_boundary(
    tmp_path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    relay_user = (
        '[Relay identity envelope]\n'
        '{"trust":"verified_relay_current_actor","actor_id":"u1",'
        '"display_name":"Alice","role":"member","actor_kind":"human"}\n'
        '[Message text]\nhello'
    )
    messages = _conversation_turns(4) + [
        {"role": "user", "content": relay_user},
        {"role": "assistant", "content": "hello Alice"},
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "latest answer"},
    ]
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "checkpoint summary",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    _wait_for_checkpoint(db, "projection-session")

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=len(messages) - 2,
    )

    assert stats["checkpoint_state"] == "ready"
    assert projected[0]["content"].startswith(relay_user)
    observation = current_relay_observation(projected[0]["content"])
    assert observation is not None
    assert observation.envelope["actor_id"] == "u1"
    db.close()


def test_checkpoint_refresh_keeps_previous_ready_view_until_replacement(
    tmp_path,
    monkeypatch,
):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("projection-session", "relay")
    compressor = _compressor()
    compressor.bind_session_state(db, "projection-session")
    messages = _conversation_turns(6)
    monkeypatch.setattr(
        compressor,
        "_generate_summary",
        lambda turns, focus_topic=None: "initial checkpoint",
    )
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=60_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
    )
    _wait_for_checkpoint(db, "projection-session")

    messages.extend(_conversation_turns(2))
    started = threading.Event()
    release = threading.Event()

    def slow_refresh(turns, focus_topic=None):
        started.set()
        release.wait(2)
        return "refreshed checkpoint"

    monkeypatch.setattr(compressor, "_generate_summary", slow_refresh)
    assert compressor.maybe_prepare_request_projection_checkpoint(
        messages,
        prompt_tokens=70_000,
        trigger_tokens=50_000,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        refresh_ratio=1.1,
    )
    assert started.wait(2)

    projected, stats = compressor.build_bounded_request_projection(
        messages,
        tail_messages=4,
        tail_tokens=1,
        summary_max_tokens=2_000,
        protect_from_index=len(messages) - 2,
    )

    assert stats["checkpoint_state"] == "ready"
    assert stats["omitted_messages"] == 8
    assert "initial checkpoint" in projected[0]["content"]
    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        checkpoint = db.get_request_projection_checkpoint("projection-session")
        if checkpoint and checkpoint["summary"] == "refreshed checkpoint":
            break
        time.sleep(0.01)
    else:
        raise AssertionError("refreshed checkpoint was not persisted")
    db.close()


def test_request_gate_returns_original_identity_below_trigger():
    class MustNotRun:
        def build_request_projection(self, *args, **kwargs):
            raise AssertionError("projection should not run below trigger")

    messages = [{"role": "user", "content": "short"}]
    agent = _projection_agent(MustNotRun(), trigger_tokens=50_000)

    result = _maybe_build_request_projection(agent, messages, effective_system="sys")

    assert result is messages


def test_request_gate_logs_metrics_and_returns_projection(caplog):
    compressor = _compressor()
    messages = [
        _tool_call("c1", "read_file", '{"path":"large.txt"}'),
        _tool_result("c1", "x" * 8_000),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]
    agent = _projection_agent(compressor)

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        result = _maybe_build_request_projection(agent, messages, effective_system="sys")

    assert result is not messages
    assert result[1]["content"].startswith("[read_file]")
    assert "Request projection applied" in caplog.text
    assert "pruned_tool_results=1" in caplog.text
    assert "saved_tokens=" in caplog.text


def test_request_gate_fails_open_to_original_history(caplog):
    class BrokenProjector:
        def build_request_projection(self, *args, **kwargs):
            raise RuntimeError("broken projection")

    messages = [{"role": "user", "content": "x" * 1_000}]
    agent = _projection_agent(BrokenProjector())

    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        result = _maybe_build_request_projection(agent, messages, effective_system="sys")

    assert result is messages
    assert "Request projection failed open" in caplog.text


def test_request_gate_discards_projection_that_does_not_save_tokens():
    class ExpandingProjector:
        def build_request_projection(self, messages, *args, **kwargs):
            return [
                {**message, "content": "expanded-" + ("x" * 8_000)}
                for message in messages
            ], 1

    messages = [{"role": "user", "content": "short"}]
    agent = _projection_agent(ExpandingProjector())

    result = _maybe_build_request_projection(
        agent,
        messages,
        effective_system="sys",
    )

    assert result is messages


def test_request_gate_shadow_mode_logs_bounded_candidate_but_sends_tool_view(
    caplog,
):
    class ShadowProjector:
        def build_request_projection(self, messages, *args, **kwargs):
            projected = [dict(message) for message in messages]
            projected[1]["content"] = "[read_file] summarized"
            return projected, 1

        def build_bounded_request_projection(
            self,
            messages,
            *,
            projected_messages,
            **kwargs,
        ):
            return projected_messages[-2:], {
                "checkpoint_state": "ready",
                "checkpoint_source": "memory",
                "omitted_messages": len(messages) - 2,
                "tail_messages": 2,
            }

    messages = [
        _tool_call("c1", "read_file"),
        _tool_result("c1", "x" * 8_000),
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "reply"},
    ]
    agent = _projection_agent(ShadowProjector())
    agent._request_projection_bounded_history_enabled = True
    agent._request_projection_shadow_mode = True

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        result = _maybe_build_request_projection(
            agent,
            messages,
            effective_system="sys",
            current_turn_user_idx=2,
        )

    assert len(result) == len(messages)
    assert result[1]["content"] == "[read_file] summarized"
    assert "Request projection shadow" in caplog.text


def test_init_agent_applies_request_projection_config():
    from agent.agent_init import init_agent
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent._base_url = ""
    agent._base_url_lower = ""
    agent._base_url_hostname = ""
    config = {
        "compression": {
            "request_projection": {
                "enabled": True,
                "trigger_tokens": "42000",
                "protect_tail_messages": "31",
                "protect_tail_tokens": "12000",
                "safe_tools_only": False,
                "bounded_history_enabled": True,
                "shadow_mode": True,
                "history_tail_messages": "44",
                "history_tail_tokens": "7000",
                "checkpoint_max_tokens": "2200",
                "checkpoint_refresh_ratio": "1.8",
            }
        }
    }

    with (
        patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(MagicMock(), None),
        ),
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.OpenAI", return_value=MagicMock()),
        patch(
            "hermes_cli.model_normalize.normalize_model_for_provider",
            return_value="test-model",
        ),
        patch("agent.credential_pool.load_pool", return_value=MagicMock()),
        patch("hermes_cli.config.load_config", return_value=config),
        patch("hermes_cli.config.get_compatible_custom_providers", return_value=[]),
        patch("agent.iteration_budget.IterationBudget"),
        patch("hermes_cli.config.cfg_get", return_value=None),
    ):
        init_agent(
            agent,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            provider="custom",
            api_mode="chat_completions",
            model="test-model",
            skip_context_files=True,
            skip_memory=True,
            quiet_mode=True,
        )

    assert agent._request_projection_enabled is True
    assert agent._request_projection_trigger_tokens == 42_000
    assert agent._request_projection_protect_tail_messages == 31
    assert agent._request_projection_protect_tail_tokens == 12_000
    assert agent._request_projection_safe_tools_only is False
    assert agent._request_projection_bounded_history_enabled is True
    assert agent._request_projection_shadow_mode is True
    assert agent._request_projection_history_tail_messages == 44
    assert agent._request_projection_history_tail_tokens == 7_000
    assert agent._request_projection_checkpoint_max_tokens == 2_200
    assert agent._request_projection_checkpoint_refresh_ratio == 1.8
