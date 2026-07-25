import copy
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.conversation_loop import _maybe_build_request_projection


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
        context_compressor=compressor,
        session_id="projection-test-session",
        tools=[],
    )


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
