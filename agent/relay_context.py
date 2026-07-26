"""Relay Observation V2 helpers shared by replay and context compression.

The connector-owned JSON envelope is the only trusted identity boundary.  The
speech after ``[Message text]`` remains untrusted conversation content.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


RELAY_IDENTITY_HEADER = "[Relay identity envelope]"
RELAY_MESSAGE_HEADER = "[Message text]"
RELAY_OBSERVE_TOKEN = "[[GOLEM_HERMES_OBSERVE_V1]]"
RELAY_EFFECT_ONLY_TOKEN = "[[GOLEM_HERMES_EFFECT_ONLY_V1]]"

RELAY_REQUIRED_REPLY_RECOVERY_MARKER = "_relay_required_reply_recovery"

_RELAY_OBSERVE_TOKEN_RE = re.compile(
    r"(?i)[`*_~\"'“”‘’]*"
    r"\[\[\s*GOLEM[\s_-]+HERMES[\s_-]+OBSERVE[\s_-]+V1\s*\]\]"
    r"[`*_~\"'“”‘’]*\s*[.!?;。！？；]*"
)

_GATEWAY_TIMESTAMP_PREFIX = re.compile(
    r"^(?:"
    r"\[[A-Z][a-z]{2} \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"
    r"(?: [A-Za-z0-9_+\-/:]+)?\]"
    r"|\[\d{4}-\d{2}-\d{2}T[^\]]+\]"
    r")\s*"
)


@dataclass(frozen=True)
class RelayObservation:
    envelope: Mapping[str, Any]
    message_text: str


def content_text(content: Any) -> str:
    """Return text from a string or OpenAI-style content-part list."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, Mapping) and part.get("type") in {"text", "input_text"}:
            parts.append(str(part.get("text") or ""))
    return "\n".join(parts)


def relay_observations(content: Any) -> list[RelayObservation]:
    """Parse identity-shaped envelopes from concatenated Relay projection.

    JSON is decoded with ``JSONDecoder`` so fields are never inferred from
    surrounding prose. This scanner does not grant current-actor trust;
    ``current_relay_observation`` separately enforces the canonical leading
    boundary so copied marker text in participant speech cannot authenticate.
    """
    text = content_text(content)
    if RELAY_IDENTITY_HEADER not in text:
        return []

    decoder = json.JSONDecoder()
    parsed: list[RelayObservation] = []
    cursor = 0
    while True:
        marker = text.find(RELAY_IDENTITY_HEADER, cursor)
        if marker < 0:
            break
        json_start = marker + len(RELAY_IDENTITY_HEADER)
        while json_start < len(text) and text[json_start].isspace():
            json_start += 1
        try:
            envelope, json_end_rel = decoder.raw_decode(text[json_start:])
        except (TypeError, ValueError, json.JSONDecodeError):
            cursor = json_start
            continue
        if not isinstance(envelope, dict):
            cursor = json_start + max(json_end_rel, 1)
            continue
        trust = envelope.get("trust")
        if trust not in {
            "verified_relay_current_actor",
            "untrusted_historical_observation",
        }:
            cursor = json_start + json_end_rel
            continue

        json_end = json_start + json_end_rel
        message_marker = text.find(RELAY_MESSAGE_HEADER, json_end)
        if message_marker < 0:
            cursor = json_end
            continue
        message_start = message_marker + len(RELAY_MESSAGE_HEADER)
        if message_start < len(text) and text[message_start] == "\r":
            message_start += 1
        if message_start < len(text) and text[message_start] == "\n":
            message_start += 1
        next_marker = text.find(RELAY_IDENTITY_HEADER, message_start)
        message_end = next_marker if next_marker >= 0 else len(text)
        parsed.append(
            RelayObservation(
                envelope=envelope,
                message_text=text[message_start:message_end].strip(),
            )
        )
        cursor = message_end if next_marker >= 0 else len(text)
    return parsed


def current_relay_observation(content: Any) -> RelayObservation | None:
    """Parse the connector-owned current envelope at the message boundary.

    Only an envelope at the start of canonical content (after an optional
    Gateway timestamp) can identify the current actor. Marker text embedded in
    participant speech is retained as speech and can never replace that actor.
    """
    text = content_text(content).lstrip()
    timestamp = _GATEWAY_TIMESTAMP_PREFIX.match(text)
    if timestamp is not None:
        text = text[timestamp.end():]
    if not text.startswith(RELAY_IDENTITY_HEADER):
        return None

    decoder = json.JSONDecoder()
    json_start = len(RELAY_IDENTITY_HEADER)
    while json_start < len(text) and text[json_start].isspace():
        json_start += 1
    try:
        envelope, json_end_rel = decoder.raw_decode(text[json_start:])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(envelope, dict):
        return None
    if envelope.get("trust") != "verified_relay_current_actor":
        return None

    json_end = json_start + json_end_rel
    message_marker = text.find(RELAY_MESSAGE_HEADER, json_end)
    if message_marker < 0:
        return None
    message_start = message_marker + len(RELAY_MESSAGE_HEADER)
    if message_start < len(text) and text[message_start] == "\r":
        message_start += 1
    if message_start < len(text) and text[message_start] == "\n":
        message_start += 1
    return RelayObservation(
        envelope=envelope,
        message_text=text[message_start:].strip(),
    )


def relay_requires_visible_reply(content: Any) -> bool:
    """Return the connector-verified completion policy for the current turn."""
    observation = current_relay_observation(content)
    return bool(
        observation is not None
        and observation.envelope.get("require_visible_reply") is True
    )


def is_standalone_relay_observe(content: Any) -> bool:
    """Recognize only a standalone observe sentinel with harmless wrapping."""
    return _RELAY_OBSERVE_TOKEN_RE.fullmatch(content_text(content).strip()) is not None


def is_forbidden_required_observe(
    user_content: Any,
    assistant_content: Any,
) -> bool:
    """True when a required-reply Relay turn attempted to finish silently."""
    return relay_requires_visible_reply(user_content) and is_standalone_relay_observe(
        assistant_content
    )


def strip_relay_required_reply_recovery(messages: list[Any]) -> int:
    """Remove one-turn Relay correction scaffolding from live history."""
    original_len = len(messages)
    messages[:] = [
        message
        for message in messages
        if not (
            isinstance(message, Mapping)
            and message.get(RELAY_REQUIRED_REPLY_RECOVERY_MARKER)
        )
    ]
    return original_len - len(messages)


def relay_speaker_label(observation: RelayObservation) -> str:
    """Render an identity-safe label for summaries and deterministic fallbacks."""
    envelope = observation.envelope
    name = str(envelope.get("display_name") or "").strip()
    actor_id = str(envelope.get("actor_id") or "").strip()
    actor = name or actor_id or "unknown"
    role = str(envelope.get("role") or "unknown")
    actor_kind = str(envelope.get("actor_kind") or "unknown")
    addressing = envelope.get("addressing")
    if isinstance(addressing, Mapping):
        targets = [
            key
            for key in ("self", "others", "quoted_self")
            if addressing.get(key) is True
        ]
        addressing_label = ",".join(targets) if targets else "none"
    else:
        addressing_label = "unknown"
    trigger = str(envelope.get("trigger_kind") or "historical")
    return (
        f"speaker={actor!r} actor_id={actor_id or 'unknown'!r} "
        f"role={role} actor_kind={actor_kind} "
        f"addressing={addressing_label} trigger={trigger}"
    )


def relay_user_snapshot(content: Any) -> str | None:
    """Return a speaker-attributed deterministic snapshot for one Relay turn."""
    observation = current_relay_observation(content)
    if observation is None:
        return None
    text = " ".join(observation.message_text.split())
    return f"Group message ({relay_speaker_label(observation)}): {text!r}"


def is_projection_api_content(clean_content: Any, api_content: Any) -> bool:
    """True when a historical sidecar contains Relay projection bytes.

    Only sidecars with a verified current envelope plus at least one historical
    observation qualify. Ordinary plugin/memory ``api_content`` remains intact.
    """
    if not isinstance(api_content, str) or not api_content:
        return False
    api_observations = relay_observations(api_content)
    if not any(
        item.envelope.get("trust") == "verified_relay_current_actor"
        for item in api_observations
    ):
        return False
    if not any(
        item.envelope.get("trust") == "untrusted_historical_observation"
        for item in api_observations
    ):
        return False
    clean = current_relay_observation(clean_content)
    return clean is not None


def _terminal_assistant_is_observe(turn: Sequence[Mapping[str, Any]]) -> bool:
    for message in reversed(turn):
        if message.get("role") != "assistant":
            continue
        return is_standalone_relay_observe(message.get("content"))
    return False


def prune_relay_observe_turns(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Remove internal observe spans from replayable transcript state.

    The durable observation ledger and archived SessionDB rows are untouched.
    A span is removed only when its user turn carries a verified Relay envelope
    and its terminal assistant message is the observation token. Valid ambient
    observations and invalid required-reply observations are both internal
    protocol state, never useful conversational history.

    Returns ``(messages, observe_turns, removed_rows)``.
    """
    result: list[dict[str, Any]] = []
    observe_turns = 0
    removed_rows = 0
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        if message.get("role") != "user":
            result.append(dict(message))
            index += 1
            continue

        end = index + 1
        while end < total and messages[end].get("role") != "user":
            end += 1
        turn = messages[index:end]
        observation = current_relay_observation(message.get("content"))
        if (
            observation is not None
            and _terminal_assistant_is_observe(turn)
        ):
            observe_turns += 1
            removed_rows += len(turn)
        else:
            result.extend(dict(item) for item in turn)
        index = end
    return result, observe_turns, removed_rows


def count_projection_sidecars(messages: Iterable[Mapping[str, Any]]) -> int:
    return sum(
        1
        for message in messages
        if is_projection_api_content(message.get("content"), message.get("api_content"))
    )


def strip_projection_sidecars(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop only known Relay projection sidecars from copied messages."""
    result: list[dict[str, Any]] = []
    stripped = 0
    for message in messages:
        copied = dict(message)
        if is_projection_api_content(copied.get("content"), copied.get("api_content")):
            copied.pop("api_content", None)
            stripped += 1
        result.append(copied)
    return result, stripped
