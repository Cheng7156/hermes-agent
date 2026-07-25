import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway import progress_reporting as progress


async def _wait_for(predicate, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition was not reached before timeout")
        await asyncio.sleep(0.005)


def _reporter(
    *,
    active,
    generated,
    delivered,
    initial_delay=0.01,
    min_interval=0.01,
    heartbeat_interval=None,
    max_messages=8,
):
    async def generate(snapshot):
        generated.append(snapshot)
        return f"natural-{snapshot.reason}"

    async def deliver(text):
        delivered.append(text)
        return True

    return progress.NaturalProgressReporter(
        current_user_request="把这个视频发给我",
        initial_delay=initial_delay,
        min_interval=min_interval,
        heartbeat_interval=heartbeat_interval,
        max_messages=max_messages,
        generate=generate,
        deliver=deliver,
        is_active=lambda: active[0],
    )


@pytest.mark.asyncio
async def test_short_run_finishes_before_initial_report():
    active = [True]
    generated = []
    delivered = []
    reporter = _reporter(
        active=active,
        generated=generated,
        delivered=delivered,
        initial_delay=0.05,
    )

    task = asyncio.create_task(reporter.run())
    await asyncio.sleep(0.01)
    active[0] = False
    await asyncio.wait_for(task, timeout=0.2)

    assert generated == []
    assert delivered == []


@pytest.mark.asyncio
async def test_long_run_gets_exactly_one_initial_natural_update():
    active = [True]
    generated = []
    delivered = []
    reporter = _reporter(
        active=active,
        generated=generated,
        delivered=delivered,
    )

    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(delivered) == 1)
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert delivered == ["natural-initial"]
    assert [snapshot.reason for snapshot in generated] == ["initial"]


def test_current_request_isolated_from_large_channel_context():
    historical = ("插件状态和贴纸讨论只是旧群聊。" * 600) + "\n"
    wrapped = (
        "[Recent channel messages]\n"
        f"{historical}"
        "[New message]\n"
        "[Relay identity envelope]\n{}\n"
        "[Message text]\n"
        "@ccff https://example.invalid/video 把这个视频发给我"
    )

    assert len(wrapped) > 8000
    assert progress.resolve_current_user_request(wrapped) == (
        "@ccff https://example.invalid/video 把这个视频发给我"
    )
    assert progress.resolve_current_user_request(
        wrapped,
        "[Message text]\n只处理这条持久化请求",
    ) == "只处理这条持久化请求"


@pytest.mark.asyncio
async def test_tool_phase_changes_are_coalesced_into_contextual_update(monkeypatch):
    monkeypatch.setattr(progress, "_PHASE_DEBOUNCE_SECONDS", 0.005)
    active = [True]
    generated = []
    delivered = []
    reporter = _reporter(
        active=active,
        generated=generated,
        delivered=delivered,
        min_interval=0.02,
    )

    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(delivered) == 1)
    reporter.note_tool_event(
        "tool.started",
        "video_download",
        "download selected video",
    )
    reporter.note_tool_event(
        "tool.completed",
        "video_download",
        duration=2.4,
    )
    reporter.note_tool_event(
        "tool.started",
        "video_transcode",
        "prepare mobile-compatible output",
    )

    await _wait_for(lambda: len(delivered) == 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    phase = generated[-1]
    assert phase.reason == "phase"
    assert phase.current_tool == {
        "tool": "video_transcode",
        "preview": "prepare mobile-compatible output",
    }
    assert [event.kind for event in phase.recent_events[-3:]] == [
        "started",
        "completed",
        "started",
    ]


@pytest.mark.asyncio
async def test_runtime_warning_is_passed_to_the_narrator_as_execution_facts(
    monkeypatch,
):
    monkeypatch.setattr(progress, "_PHASE_DEBOUNCE_SECONDS", 0.005)
    active = [True]
    generated = []
    delivered = []
    reporter = _reporter(
        active=active,
        generated=generated,
        delivered=delivered,
        min_interval=0.0,
    )

    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(delivered) == 1)
    reporter.note_runtime_event(
        "inactivity_warning",
        "No execution activity for 300 seconds. The run will stop "
        "automatically in 300 seconds if activity does not resume.",
        is_error=True,
    )

    await _wait_for(lambda: len(delivered) == 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    event = generated[-1].recent_events[-1]
    assert generated[-1].reason == "warning"
    assert event.kind == "inactivity_warning"
    assert event.is_error is True
    assert "300 seconds" in event.preview
    assert "tool" not in event.as_dict()


@pytest.mark.asyncio
async def test_phase_generated_during_new_transition_is_rebuilt_from_latest_state(
    monkeypatch,
):
    monkeypatch.setattr(progress, "_PHASE_DEBOUNCE_SECONDS", 0.005)
    active = [True]
    phase_started = asyncio.Event()
    release_first_phase = asyncio.Event()
    phase_snapshots = []
    delivered = []

    async def generate(snapshot):
        if snapshot.reason == "phase":
            phase_snapshots.append(snapshot)
            if len(phase_snapshots) == 1:
                phase_started.set()
                await release_first_phase.wait()
        return f"natural-{snapshot.reason}-{len(phase_snapshots)}"

    async def deliver(text):
        delivered.append(text)
        return True

    reporter = progress.NaturalProgressReporter(
        current_user_request="处理视频",
        initial_delay=0.005,
        min_interval=0.0,
        heartbeat_interval=None,
        max_messages=8,
        generate=generate,
        deliver=deliver,
        is_active=lambda: active[0],
    )
    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(delivered) == 1)
    reporter.note_tool_event("tool.started", "download", "download video")
    await asyncio.wait_for(phase_started.wait(), timeout=0.2)
    reporter.note_tool_event("tool.started", "transcode", "convert video")
    release_first_phase.set()

    await _wait_for(lambda: len(delivered) == 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(phase_snapshots) == 2
    assert phase_snapshots[-1].current_tool == {
        "tool": "transcode",
        "preview": "convert video",
    }
    assert delivered[-1] == "natural-phase-2"


@pytest.mark.asyncio
async def test_heartbeat_continues_after_initial_update():
    active = [True]
    generated = []
    delivered = []
    reporter = _reporter(
        active=active,
        generated=generated,
        delivered=delivered,
        heartbeat_interval=0.025,
    )

    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(delivered) == 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [snapshot.reason for snapshot in generated[:2]] == [
        "initial",
        "heartbeat",
    ]


@pytest.mark.asyncio
async def test_generation_result_is_dropped_after_run_invalidation():
    active = [True]
    generation_started = asyncio.Event()
    release_generation = asyncio.Event()
    delivered = []

    async def generate(_snapshot):
        generation_started.set()
        await release_generation.wait()
        return "已经开始下载了。"

    async def deliver(text):
        delivered.append(text)
        return True

    reporter = progress.NaturalProgressReporter(
        current_user_request="下载视频",
        initial_delay=0.005,
        min_interval=0.01,
        heartbeat_interval=None,
        max_messages=8,
        generate=generate,
        deliver=deliver,
        is_active=lambda: active[0],
    )
    task = asyncio.create_task(reporter.run())
    await asyncio.wait_for(generation_started.wait(), timeout=0.2)
    active[0] = False
    release_generation.set()
    await asyncio.wait_for(task, timeout=0.2)

    assert delivered == []


@pytest.mark.asyncio
async def test_delivery_failure_is_isolated_from_gateway_task():
    active = [True]
    attempts = []

    async def generate(_snapshot):
        return "我正在处理。"

    async def deliver(text):
        attempts.append(text)
        raise RuntimeError("relay unavailable")

    reporter = progress.NaturalProgressReporter(
        current_user_request="处理任务",
        initial_delay=0.005,
        min_interval=0.01,
        heartbeat_interval=None,
        max_messages=8,
        generate=generate,
        deliver=deliver,
        is_active=lambda: active[0],
    )
    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: len(attempts) == 1)

    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_narration_failure_does_not_fall_back_to_a_static_phrase():
    active = [True]
    attempts = []
    delivered = []

    async def generate(snapshot):
        attempts.append(snapshot.reason)
        raise RuntimeError("narrator unavailable")

    async def deliver(text):
        delivered.append(text)
        return True

    reporter = progress.NaturalProgressReporter(
        current_user_request="处理任务",
        initial_delay=0.005,
        min_interval=0.05,
        heartbeat_interval=None,
        max_messages=8,
        generate=generate,
        deliver=deliver,
        is_active=lambda: active[0],
    )
    task = asyncio.create_task(reporter.run())
    await _wait_for(lambda: attempts == ["initial"])

    assert delivered == []
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_generator_uses_live_state_and_returns_model_wording(monkeypatch):
    captured = {}

    async def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="<think>hidden</think>已经找到视频，正在下载处理。"
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "agent.auxiliary_client.async_call_llm",
        fake_call_llm,
    )
    snapshot = progress.ProgressSnapshot(
        reason="phase",
        elapsed_seconds=12,
        current_user_request="把视频发给我",
        current_tool={"tool": "video_download", "preview": "selected video"},
        recent_events=(
            progress.ProgressEvent(
                kind="started",
                tool_name="video_download",
                preview="selected video",
            ),
        ),
    )

    result = await progress.generate_progress_message(
        snapshot,
        main_runtime={"provider": "zai", "model": "glm-5-turbo"},
    )

    assert result == "已经找到视频，正在下载处理。"
    assert captured["task"] == "progress_narration"
    assert captured["reasoning_config"] == {"enabled": False, "effort": "none"}
    assert "inactivity_warning" in captured["messages"][0]["content"]
    payload = json.loads(captured["messages"][1]["content"])
    assert payload["current_user_request"] == "把视频发给我"
    assert payload["response_language"] == "Chinese"
    assert "assistant_tone_sample" not in payload
    assert payload["current_execution"]["tool"] == "video_download"
    assert captured["main_runtime"]["model"] == "glm-5-turbo"

    from agent.auxiliary_client import _build_call_kwargs

    wire_kwargs = _build_call_kwargs(
        "zai",
        "glm-5-turbo",
        captured["messages"],
        reasoning_config=captured["reasoning_config"],
    )
    assert wire_kwargs["extra_body"]["thinking"] == {"type": "disabled"}
