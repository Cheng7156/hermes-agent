"""Deterministic, model-written progress updates for gateway runs.

The scheduler in this module decides *when* a user should hear from Hermes.
The wording is generated from the live run snapshot by an auxiliary LLM call,
so progress remains contextual without depending on the main model voluntarily
emitting commentary.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Deque, Optional


logger = logging.getLogger(__name__)

_MAX_REQUEST_CHARS = 1200
_MAX_PREVIEW_CHARS = 500
_MAX_OUTPUT_CHARS = 240
_PHASE_DEBOUNCE_SECONDS = 0.75
_CURRENT_REQUEST_MARKERS = ("[New message]", "[Message text]")


def _clean_context_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    try:
        from agent.redact import redact_sensitive_text

        text = redact_sensitive_text(text)
    except Exception:
        pass
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _clean_generated_text(value: Any) -> str:
    text = str(value or "").strip()
    try:
        from agent.agent_runtime_helpers import strip_think_blocks

        text = strip_think_blocks(None, text).strip()
    except Exception:
        pass
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    text = _clean_context_text(text, _MAX_OUTPUT_CHARS)
    return "" if text in {"(empty)", "NO_UPDATE"} else text


def _response_language_hint(text: str) -> str:
    if re.search(r"[\u3400-\u9fff]", text):
        return "Chinese"
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af]", text):
        return "Korean"
    return "same language as current_user_request"


def resolve_current_user_request(
    message_text: Any,
    persisted_text: Any = None,
) -> str:
    """Prefer persisted turn text, then strip any channel-history envelope."""
    persisted = str(persisted_text or "").strip()
    text = persisted or str(message_text or "").strip()
    latest_index = -1
    latest_marker = ""
    for marker in _CURRENT_REQUEST_MARKERS:
        index = text.rfind(marker)
        if index > latest_index:
            latest_index = index
            latest_marker = marker
    if latest_index >= 0:
        text = text[latest_index + len(latest_marker) :].strip()
    return text


@dataclass(frozen=True)
class ProgressEvent:
    kind: str
    tool_name: str = ""
    preview: str = ""
    duration_seconds: Optional[float] = None
    is_error: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.tool_name:
            payload["tool"] = self.tool_name
        if self.preview:
            payload["preview"] = self.preview
        if self.duration_seconds is not None:
            payload["duration_seconds"] = round(self.duration_seconds, 1)
        if self.is_error:
            payload["error"] = True
        return payload


@dataclass(frozen=True)
class ProgressSnapshot:
    reason: str
    elapsed_seconds: int
    current_user_request: str
    current_tool: Optional[dict[str, str]]
    recent_events: tuple[ProgressEvent, ...]

    def prompt_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reason": self.reason,
            "elapsed_seconds": self.elapsed_seconds,
            "current_user_request": self.current_user_request,
            "response_language": _response_language_hint(
                self.current_user_request
            ),
            "recent_execution_events": [event.as_dict() for event in self.recent_events],
        }
        if self.current_tool:
            payload["current_execution"] = self.current_tool
        return payload


_NARRATOR_INSTRUCTIONS = """You write one brief, natural progress update as the assistant who is currently handling the user's request.

The current_user_request field is the only conversational context for this turn. It has already been isolated from channel history. Never mention or infer prior messages, older tasks, previous attempts, or unrelated channel topics. Use execution fields only as factual state for this same request.

The response_language field is mandatory. Write the entire update in that language and never default to English when it says Chinese, Japanese, or Korean. Say what has actually started, changed, completed, or failed and what is happening next. For an initial update, use casual first-person action wording about what you are checking or doing now; do not merely restate that you are processing the user's request. For a heartbeat, describe the known current phase without inventing progress.

Warning and error events are high-priority facts, not tone suggestions. If the latest event is an inactivity_warning, explicitly say that execution has had no activity and will be stopped automatically after the supplied remaining time unless activity resumes. Preserve its timing and consequence while wording it naturally.

Keep it to one conversational sentence. Do not mention internal tool names, prompts, models, telemetry, or this narration task. Do not expose raw commands, URLs, paths, identifiers, or secrets. Do not claim the requested result is complete unless the execution events prove it. Return only the message text, with no label, list, markdown, or quotation marks."""


async def generate_progress_message(
    snapshot: ProgressSnapshot,
    *,
    main_runtime: Optional[dict[str, Any]] = None,
) -> str:
    """Generate one grounded progress sentence without touching chat history."""
    from agent.auxiliary_client import async_call_llm, extract_content_or_reasoning

    response = await asyncio.wait_for(
        async_call_llm(
            task="progress_narration",
            messages=[
                {"role": "system", "content": _NARRATOR_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": json.dumps(
                        snapshot.prompt_payload(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ],
            max_tokens=96,
            temperature=0.4,
            reasoning_config={"enabled": False, "effort": "none"},
            main_runtime=main_runtime,
        ),
        timeout=12.0,
    )
    return _clean_generated_text(extract_content_or_reasoning(response))


class NaturalProgressReporter:
    """Coalesce run events and deterministically schedule natural updates."""

    def __init__(
        self,
        *,
        current_user_request: str,
        initial_delay: Optional[float],
        min_interval: float,
        heartbeat_interval: Optional[float],
        max_messages: int,
        generate: Callable[[ProgressSnapshot], Awaitable[str]],
        deliver: Callable[[str], Awaitable[bool]],
        is_active: Callable[[], bool],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        self._loop = loop or asyncio.get_running_loop()
        self._current_user_request = _clean_context_text(
            current_user_request, _MAX_REQUEST_CHARS
        )
        self._initial_delay = initial_delay
        self._min_interval = max(0.0, float(min_interval))
        self._heartbeat_interval = heartbeat_interval
        self._max_messages = max(1, int(max_messages))
        self._generate = generate
        self._deliver = deliver
        self._is_active = is_active

        self._started_at = self._loop.time()
        self._last_visible_at = self._started_at
        self._last_attempt_at: Optional[float] = None
        self._failure_count = 0
        self._visible_messages = 0
        self._event_revision = 0
        self._reported_event_revision = 0
        self._pending_since: Optional[float] = None
        self._current_tool: Optional[dict[str, str]] = None
        self._recent_events: Deque[ProgressEvent] = deque(maxlen=6)
        self._wakeup = asyncio.Event()
        self._closed = False

    def note_tool_event(
        self,
        event_type: str,
        tool_name: str,
        preview: str = "",
        *,
        duration: Optional[float] = None,
        is_error: bool = False,
    ) -> None:
        """Thread-safe ingress for agent tool lifecycle callbacks."""
        if self._closed or event_type not in {"tool.started", "tool.completed"}:
            return
        try:
            self._loop.call_soon_threadsafe(
                self._record_tool_event,
                event_type,
                tool_name,
                preview,
                duration,
                is_error,
            )
        except RuntimeError:
            pass

    def note_runtime_event(
        self,
        kind: str,
        preview: str = "",
        *,
        is_error: bool = False,
    ) -> None:
        """Queue a non-tool runtime fact for model-written narration."""
        if self._closed:
            return
        try:
            self._loop.call_soon_threadsafe(
                self._record_runtime_event,
                kind,
                preview,
                is_error,
            )
        except RuntimeError:
            pass

    def _record_tool_event(
        self,
        event_type: str,
        tool_name: str,
        preview: str,
        duration: Optional[float],
        is_error: bool,
    ) -> None:
        if self._closed:
            return
        now = self._loop.time()
        name = _clean_context_text(tool_name, 80)
        clean_preview = _clean_context_text(preview, _MAX_PREVIEW_CHARS)
        event = ProgressEvent(
            kind="started" if event_type == "tool.started" else "completed",
            tool_name=name or "unknown",
            preview=clean_preview,
            duration_seconds=float(duration) if duration is not None else None,
            is_error=bool(is_error),
        )
        self._recent_events.append(event)
        self._event_revision += 1
        # Debounce from the most recent transition, not the first one in a
        # burst, so rapid tool chains produce one phase update instead of one
        # auxiliary call per event.
        self._pending_since = now
        if event_type == "tool.started":
            self._current_tool = {"tool": event.tool_name}
            if event.preview:
                self._current_tool["preview"] = event.preview
        elif self._current_tool and self._current_tool.get("tool") == event.tool_name:
            self._current_tool = None
        self._wakeup.set()

    def _record_runtime_event(
        self,
        kind: str,
        preview: str,
        is_error: bool,
    ) -> None:
        if self._closed:
            return
        self._recent_events.append(
            ProgressEvent(
                kind=_clean_context_text(kind, 80) or "runtime",
                preview=_clean_context_text(preview, _MAX_PREVIEW_CHARS),
                is_error=bool(is_error),
            )
        )
        self._event_revision += 1
        self._pending_since = self._loop.time()
        self._wakeup.set()

    def _active(self) -> bool:
        try:
            return bool(self._is_active())
        except Exception:
            logger.debug("progress reporter active check failed", exc_info=True)
            return False

    def _retry_due(self) -> float:
        if self._last_attempt_at is None or self._failure_count == 0:
            return self._started_at
        base = max(1.0, min(self._min_interval or 5.0, 10.0))
        delay = base * (2 ** min(self._failure_count, 3))
        if self._heartbeat_interval is not None:
            delay = min(delay, max(base, self._heartbeat_interval))
        return self._last_attempt_at + delay

    def _next_due(self, now: float) -> Optional[tuple[str, float]]:
        if self._visible_messages >= self._max_messages:
            return None

        candidates: list[tuple[str, float, int]] = []
        retry_due = self._retry_due()
        if self._visible_messages == 0 and self._initial_delay is not None:
            candidates.append(
                (
                    "initial",
                    max(self._started_at + self._initial_delay, retry_due),
                    0,
                )
            )
        elif self._event_revision > self._reported_event_revision:
            pending_since = self._pending_since or now
            event_reason = (
                "warning"
                if self._recent_events
                and self._recent_events[-1].kind.endswith("_warning")
                else "phase"
            )
            candidates.append(
                (
                    event_reason,
                    max(
                        pending_since + _PHASE_DEBOUNCE_SECONDS,
                        self._last_visible_at + self._min_interval,
                        retry_due,
                    ),
                    1,
                )
            )

        if self._visible_messages > 0 and self._heartbeat_interval is not None:
            candidates.append(
                (
                    "heartbeat",
                    max(self._last_visible_at + self._heartbeat_interval, retry_due),
                    2,
                )
            )

        if not candidates:
            return None
        reason, due, _ = min(candidates, key=lambda item: (item[1], item[2]))
        return reason, due

    def _snapshot(self, reason: str) -> ProgressSnapshot:
        return ProgressSnapshot(
            reason=reason,
            elapsed_seconds=max(0, int(self._loop.time() - self._started_at)),
            current_user_request=self._current_user_request,
            current_tool=dict(self._current_tool) if self._current_tool else None,
            recent_events=tuple(self._recent_events),
        )

    async def run(self) -> None:
        """Run until cancelled, invalidated, or the per-run message cap is hit."""
        try:
            while self._active() and self._visible_messages < self._max_messages:
                now = self._loop.time()
                next_due = self._next_due(now)
                if next_due is None:
                    self._wakeup.clear()
                    await self._wakeup.wait()
                    continue

                reason, due = next_due
                if due > now:
                    self._wakeup.clear()
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=due - now)
                        continue
                    except asyncio.TimeoutError:
                        pass

                if not self._active():
                    return

                captured_event_revision = self._event_revision
                snapshot = self._snapshot(reason)
                self._last_attempt_at = self._loop.time()
                try:
                    text = await self._generate(snapshot)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._failure_count += 1
                    logger.warning(
                        "Natural progress narration failed for %s update",
                        reason,
                        exc_info=True,
                    )
                    continue

                if not text:
                    self._failure_count += 1
                    continue
                if not self._active():
                    return
                if (
                    reason in {"phase", "warning"}
                    and self._event_revision != captured_event_revision
                ):
                    continue

                try:
                    delivered = bool(await self._deliver(text))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    delivered = False
                    logger.debug("Natural progress delivery failed", exc_info=True)
                if not delivered:
                    self._failure_count += 1
                    continue

                self._visible_messages += 1
                self._last_visible_at = self._loop.time()
                self._failure_count = 0
                self._reported_event_revision = captured_event_revision
                if self._event_revision == captured_event_revision:
                    self._pending_since = None
        finally:
            self._closed = True
