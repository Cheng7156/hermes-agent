from __future__ import annotations

import asyncio
import json
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gateway.relay.ws_transport as ws_transport_module
from gateway.config import PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType, ProcessingOutcome
from gateway.relay.actor_context import (
    current_dispatch_claim,
    current_invocation_id,
    reset_verified_actor,
    set_verified_actor,
)
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CapabilityDescriptor, CONTRACT_VERSION
from gateway.relay.ws_transport import (
    WebSocketRelayTransport,
    _GOLEM_EFFECT_ONLY_TOKEN,
    _GOLEM_OBSERVE_TOKEN,
    _dispatch_owner_definitely_dead,
    _event_from_wire,
    _new_dispatch_owner_identity,
)
from gateway.run import _clean_api_and_transcript_user_text
from gateway.session import SessionSource


def _descriptor() -> CapabilityDescriptor:
    return CapabilityDescriptor(
        contract_version=CONTRACT_VERSION,
        platform="relay",
        label="Relay",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
    )


def test_dispatch_owner_liveness_is_conservative_and_boot_fenced(monkeypatch):
    current = _new_dispatch_owner_identity()
    assert not _dispatch_owner_definitely_dead(current)
    assert not _dispatch_owner_definitely_dead("relay-owner-opaque|unknown")
    monkeypatch.setattr(ws_transport_module, "_linux_boot_id", lambda: "new-boot")
    assert _dispatch_owner_definitely_dead(
        "relay-owner-v1|old-boot|123|456|nonce"
    )


def test_nested_actor_rebind_preserves_dispatch_fence():
    outer = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 7
    )
    try:
        inner = set_verified_actor(
            {"role": "owner_of_this_agent"}, "invoke-1"
        )
        try:
            assert current_dispatch_claim() == ("lease-1", 7)
        finally:
            reset_verified_actor(inner)
        assert current_dispatch_claim() == ("lease-1", 7)
    finally:
        reset_verified_actor(outer)


def _v2_descriptor(**overrides) -> CapabilityDescriptor:
    values = dict(
        contract_version=CONTRACT_VERSION,
        platform="relay",
        label="Relay",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
        observation_protocol_version=1,
        supports_observe_batch_v1=True,
        supports_invoke_observation_v1=True,
        supports_durable_run_result_v1=True,
        supports_verified_actor_v1=True,
        supports_run_terminated_v1=True,
        recent_raw_messages=12,
        max_projection_tokens=2048,
    )
    values.update(overrides)
    return CapabilityDescriptor(**values)


@pytest.mark.asyncio
async def test_adapter_inbound_waits_for_background_processing_completion():
    adapter = RelayAdapter(PlatformConfig(), _descriptor())
    captured = {}

    async def handle_message(event):
        captured["event"] = event

    adapter.handle_message = handle_message
    event = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=adapter.platform,
            chat_id="room-1",
            chat_type="group",
            relay_invocation_id="invoke-1",
        ),
    )
    task = asyncio.create_task(adapter._on_inbound(event))
    await asyncio.sleep(0)
    assert not task.done()
    completion = getattr(captured["event"], "_relay_processing_completion")
    completion.set_result(ProcessingOutcome.SUCCESS)
    await task


@pytest.mark.asyncio
async def test_relay_queued_followup_preserves_its_invocation_context():
    adapter = RelayAdapter(PlatformConfig(), _descriptor())
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    seen = []

    async def handle_message(event):
        seen.append((event.text, current_invocation_id()))
        if event.text == "first":
            first_started.set()
            await release_first.wait()

    adapter._message_handler = handle_message

    def event(text, invocation_id):
        return MessageEvent(
            text=text,
            message_type=MessageType.TEXT,
            source=SessionSource(
                platform=adapter.platform,
                chat_id="room-1",
                chat_type="group",
                relay_invocation_id=invocation_id,
            ),
        )

    first_token = set_verified_actor({}, "invoke-1", "lease-1", 1)
    first_task = asyncio.create_task(adapter._on_inbound(event("first", "invoke-1")))
    await first_started.wait()
    reset_verified_actor(first_token)

    second_token = set_verified_actor({}, "invoke-2", "lease-2", 2)
    second_task = asyncio.create_task(adapter._on_inbound(event("second", "invoke-2")))
    await asyncio.sleep(0)
    reset_verified_actor(second_token)
    release_first.set()
    await asyncio.gather(first_task, second_task)

    assert seen == [("first", "invoke-1"), ("second", "invoke-2")]


@pytest.mark.asyncio
async def test_relay_startup_defer_does_not_complete_before_replay():
    adapter = RelayAdapter(PlatformConfig(), _descriptor())
    calls = []
    first_call = asyncio.Event()

    async def handle_message(event):
        calls.append(current_invocation_id())
        first_call.set()

    adapter._message_handler = handle_message
    event = MessageEvent(
        text="queued-during-startup",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=adapter.platform,
            chat_id="room-1",
            chat_type="group",
            relay_invocation_id="invoke-startup",
        ),
    )
    event._hermes_startup_restore_deferred = True
    token = set_verified_actor({}, "invoke-startup", "lease-startup", 1)
    task = asyncio.create_task(adapter._on_inbound(event))
    await first_call.wait()
    while adapter._active_sessions:
        await asyncio.sleep(0)
    reset_verified_actor(token)
    assert not task.done()

    event._hermes_startup_restore_deferred = False
    await adapter.handle_message(event)
    await task
    assert calls == ["invoke-startup", "invoke-startup"]


class _Store:
    def __init__(self, observation=None, status="completed", projection=None):
        self.observation = observation
        self.status = status
        self.projection = list(projection or [])
        self.projection_calls = []
        self.proposals = []
        self.receipts = []
        self.releases = []
        self.repairs = []
        self.terminations = []

    def commit_relay_proposal(
        self, invocation_id, action, *, dispatch_token=None, dispatch_generation=None
    ):
        self.proposals.append(
            (invocation_id, dict(action), dispatch_token, dispatch_generation)
        )
        self.status = "proposal_pending"
        return {"status": "committed"}

    def record_relay_proposal_receipt(self, proposal_id, result):
        self.receipts.append((proposal_id, dict(result)))
        self.status = "completed"
        return {"status": "committed"}

    def commit_observation_batch(self, conversation_id, observations, *, batch_hash=None):
        return {
            "durable_through_conversation_seq": observations[-1]["conversation_seq"],
            "highest_seen_conversation_seq": observations[-1]["conversation_seq"],
            "items": [{"observation_id": observations[-1]["observation_id"], "status": "committed"}],
            "gaps": [],
        }

    def get_conversation_observation(self, observation_id):
        return self.observation

    def observation_projection(self, *args, **kwargs):
        self.projection_calls.append((args, kwargs))
        return list(self.projection)

    def get_relay_invocation_status(self, invocation_id):
        return {"status": self.status}

    def renew_relay_invocation_claim(self, *args, **kwargs):
        return "terminal" if self.status in {"proposal_pending", "completed"} else "renewed"

    def release_relay_invocation_claim(self, *args):
        self.releases.append(args)
        return True

    def repair_invalid_required_observe_proposal(self, invocation_id):
        self.repairs.append(invocation_id)
        self.status = "admitted"
        return {"status": "repaired"}

    def terminate_invalid_required_observe_proposal(self, invocation_id):
        self.terminations.append(invocation_id)
        self.status = "terminated"
        return {"status": "terminated"}


def _transport(store=None) -> WebSocketRelayTransport:
    transport = object.__new__(WebSocketRelayTransport)
    transport._observation_v2_enabled = True
    transport._observation_db = store or _Store()
    transport._observation_projection_limit = 40
    transport._observation_projection_tokens = 24576
    transport._invocation_tasks = set()
    transport._invocation_task_by_id = {}
    transport._invocation_dispatch_owner = "this-owner"
    transport._reconcile_pending = {}
    transport._reconcile_task = None
    transport._closing = False
    transport._outbound_timeout_s = 1.0
    async def _request_response(action, *, platform=None):
        return {
            "success": True,
            "proposal_id": action.get("proposal_id"),
            "invocation_id": action.get("invocation_id"),
            "result_hash": action.get("result_hash"),
            "disposition": "committed",
        }
    transport._request_response = AsyncMock(side_effect=_request_response)
    transport._send = AsyncMock()
    transport._inbound = AsyncMock()
    return transport


@pytest.mark.asyncio
async def test_golem_invocation_status_response_resolves_reconciliation_query():
    transport = _transport()
    pending = asyncio.create_task(
        transport._query_golem_invocation_status("invoke-1")
    )
    while not transport._send.await_args_list:
        await asyncio.sleep(0)
    request = transport._send.await_args.args[0]
    assert request["type"] == "golem_invocation_status_v1"
    assert request["invocation_id"] == "invoke-1"

    await transport._handle_frame(json.dumps({
        "type": "golem_invocation_status_result_v1",
        "request_id": request["request_id"],
        "invocation_id": "invoke-1",
        "status": "succeeded",
        "run_id": "run-1",
        "proposal_id": "proposal-1",
        "result_hash": "hash-1",
        "outbox_ids": ["outbox-1"],
    }))
    result = await pending
    assert result["status"] == "succeeded"
    assert result["outbox_ids"] == ["outbox-1"]
    assert transport._reconcile_pending == {}


@pytest.mark.asyncio
async def test_foreign_live_lease_returns_retryable_non_admission_ack():
    class BusyStore(_Store):
        def admit_relay_invocation(self, frame):
            return {"status": "duplicate", "state": "running"}

        def claim_relay_invocation(self, *args, **kwargs):
            return {
                "status": "duplicate", "state": "running",
                "owned_by_requester": False, "retry_after": 23.5,
            }

    transport = _transport(BusyStore())
    await transport._handle_invoke_observation_v1(
        {"request_id": "r1", "invocation_id": "invoke-1"}
    )
    ack = transport._send.await_args.args[0]
    assert ack["type"] == "invocation_ack_v1"
    assert ack["status"] == "retryable_busy"
    assert ack["retry_after"] == 23.5
    transport._inbound.assert_not_awaited()
    assert not transport._invocation_tasks


@pytest.mark.asyncio
async def test_same_owner_live_task_keeps_duplicate_admission_ack():
    class SameOwnerStore(_Store):
        def admit_relay_invocation(self, frame):
            return {"status": "duplicate", "state": "running"}

        def claim_relay_invocation(self, *args, **kwargs):
            return {
                "status": "duplicate", "state": "running",
                "owned_by_requester": True, "retry_after": 20.0,
            }

    transport = _transport(SameOwnerStore())
    async def block_forever():
        await asyncio.Future()

    live_task = asyncio.create_task(block_forever())
    transport._invocation_tasks.add(live_task)
    transport._invocation_task_by_id["invoke-1"] = live_task
    try:
        await transport._handle_invoke_observation_v1(
            {"request_id": "r1", "invocation_id": "invoke-1"}
        )
        ack = transport._send.await_args.args[0]
        assert ack["status"] == "duplicate"
    finally:
        live_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await live_task


@pytest.mark.asyncio
async def test_poisoned_required_observe_is_repaired_and_dispatched_again():
    class PoisonedStore(_Store):
        def __init__(self):
            super().__init__(_observation(), status="completed")
            self.admissions = 0
            self.repairs = []

        def admit_relay_invocation(self, frame):
            self.admissions += 1
            if self.admissions == 1:
                return {
                    "status": "duplicate",
                    "state": "proposal_pending",
                    "result": {"result_kind": "observe"},
                }
            return {"status": "duplicate", "state": "admitted"}

        def repair_invalid_required_observe_proposal(self, invocation_id):
            self.repairs.append(invocation_id)
            return {"status": "repaired", "proposal_id": "poisoned-proposal"}

        def claim_relay_invocation(self, *args, **kwargs):
            return {
                "status": "claimed",
                "state": "running",
                "dispatch_token": "lease-2",
                "dispatch_generation": 2,
            }

    store = PoisonedStore()
    transport = _transport(store)
    await transport._handle_invoke_observation_v1(
        {
            "request_id": "r1",
            "invocation_id": "invoke-1",
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 1,
            "require_visible_reply": True,
            "agent_session": {"platform": "relay", "chat_id": "room"},
        }
    )
    await asyncio.gather(*list(transport._invocation_tasks))
    assert store.repairs == ["invoke-1"]
    assert store.admissions == 2
    assert transport._inbound.await_count == 1
    assert transport._send.await_args_list[0].args[0]["state"] == "admitted"


@pytest.mark.asyncio
async def test_v2_notify_false_send_remains_progress_not_durable():
    transport = _transport()
    token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 1
    )
    action = {"op": "send", "chat_id": "room", "content": "working", "metadata": {"notify": False}}
    try:
        await transport.send_outbound(action)
    finally:
        reset_verified_actor(token)
    sent = transport._request_response.await_args.args[0]
    assert sent == action
    assert sent["op"] == "send"


@pytest.mark.asyncio
async def test_v2_notify_true_send_is_wrapped_as_durable_visible_reply():
    store = _Store()
    transport = _transport(store)
    token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 1
    )
    try:
        await transport.send_outbound(
            {"op": "send", "chat_id": "room", "content": "final answer", "metadata": {"notify": True}}
        )
    finally:
        reset_verified_actor(token)
    sent = transport._request_response.await_args.args[0]
    assert sent["op"] == "commit_run_result_v1"
    assert sent["result_kind"] == "visible_reply"
    assert sent["content"] == "final answer"
    assert store.proposals and store.receipts
    assert store.proposals[0][2:] == ("lease-1", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "token",
    [_GOLEM_OBSERVE_TOKEN, _GOLEM_EFFECT_ONLY_TOKEN, "[[GOLEM_HERMES_FUTURE_V2]]"],
)
async def test_v2_visible_reply_strips_embedded_internal_token(token):
    store = _Store()
    transport = _transport(store)
    actor_token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 1
    )
    try:
        await transport.send_outbound(
            {
                "op": "send",
                "chat_id": "room",
                "content": f"final answer\n\n`{token}`。",
                "metadata": {"notify": True},
            }
        )
    finally:
        reset_verified_actor(actor_token)

    sent = transport._request_response.await_args.args[0]
    assert sent["result_kind"] == "visible_reply"
    assert sent["content"] == "final answer"
    assert token not in store.proposals[0][1]["content"]


@pytest.mark.asyncio
async def test_v2_durable_reply_preserves_delivery_anchor_in_hash():
    store = _Store()
    transport = _transport(store)
    token = set_verified_actor(
        {"role": "participant_not_owner"}, "invoke-1", "lease-1", 1
    )
    try:
        await transport.send_outbound(
            {
                "op": "send",
                "chat_id": "room",
                "content": "anchored answer",
                "reply_to": "wechat-message-42",
                "metadata": {
                    "notify": True,
                    "mention_actor_id": "wxid_alice",
                    "mention_actor_name": "Alice",
                },
            }
        )
    finally:
        reset_verified_actor(token)

    sent = transport._request_response.await_args.args[0]
    assert sent["delivery"] == {
        "reply_to_message_id": "wechat-message-42",
        "mention_actor_id": "wxid_alice",
        "mention_actor_name": "Alice",
    }
    assert store.proposals[0][1]["delivery"] == sent["delivery"]


@pytest.mark.asyncio
async def test_v2_long_reply_forms_one_complete_terminal_proposal():
    store = _Store()
    transport = _transport(store)
    content = "long-tail-" * 1200
    token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 1
    )
    try:
        result = await transport.send_outbound(
            {
                "op": "send",
                "chat_id": "room",
                "content": content,
                "metadata": {"notify": True},
            }
        )
    finally:
        reset_verified_actor(token)
    assert result["success"] is True
    assert transport._request_response.await_count == 1
    assert len(store.proposals) == 1
    assert store.proposals[0][1]["content"] == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "kind"),
    [
        (_GOLEM_OBSERVE_TOKEN, "observe"),
        (f"`{_GOLEM_OBSERVE_TOKEN}`。", "observe"),
        (_GOLEM_EFFECT_ONLY_TOKEN, "effect_only"),
        (f"**{_GOLEM_EFFECT_ONLY_TOKEN}**!", "effect_only"),
    ],
)
async def test_v2_terminal_tokens_map_to_non_visible_results(content, kind):
    transport = _transport()
    token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-1", "lease-1", 1
    )
    try:
        await transport.send_outbound(
            {"op": "send", "chat_id": "room", "content": content, "metadata": {"notify": True}}
        )
    finally:
        reset_verified_actor(token)
    sent = transport._request_response.await_args.args[0]
    assert sent["result_kind"] == kind
    assert sent["content"] is None


@pytest.mark.asyncio
async def test_rejected_required_observe_terminates_pending_proposal_immediately():
    store = _Store()
    transport = _transport(store)
    transport._request_response = AsyncMock(return_value={
        "success": False,
        "error": "invalid observe result",
    })
    token = set_verified_actor(
        {"role": "owner_of_this_agent"}, "invoke-required", "lease-1", 1
    )
    try:
        result = await transport.send_outbound({
            "op": "commit_run_result_v1",
            "invocation_id": "invoke-required",
            "proposal_id": "proposal-required",
            "result_kind": "observe",
            "content": None,
            "effects": [],
        })
    finally:
        reset_verified_actor(token)

    assert result["success"] is False
    assert store.repairs == []
    assert store.terminations == ["invoke-required"]
    assert store.status == "terminated"


def test_current_envelope_has_run_specific_completion_policy():
    observation = _observation()
    required = WebSocketRelayTransport._trusted_observation_envelope(
        observation,
        current=True,
        trigger_kind="explicit",
        require_visible_reply=True,
    )
    ambient = WebSocketRelayTransport._trusted_observation_envelope(
        observation,
        current=True,
        trigger_kind="ambient",
        require_visible_reply=False,
    )
    historical = WebSocketRelayTransport._trusted_observation_envelope(
        observation,
        current=False,
    )

    assert "A visible reply is required" in required
    assert _GOLEM_OBSERVE_TOKEN not in required
    assert "You may remain silent" in ambient
    assert _GOLEM_OBSERVE_TOKEN in ambient
    assert "[Relay completion policy]" not in historical


@pytest.mark.asyncio
async def test_observation_ack_echoes_batch_hash():
    transport = _transport()
    observation = {"observation_id": "o1", "conversation_seq": 1}
    await transport._handle_observe_batch_v1(
        {
            "type": "observe_batch_v1",
            "request_id": "r1",
            "batch_id": "b1",
            "batch_hash": "hash-1",
            "conversation_id": "c1",
            "first_conversation_seq": 1,
            "last_conversation_seq": 1,
            "observations": [observation],
        }
    )
    ack = transport._send.await_args.args[0]
    assert ack["type"] == "observation_ack_v1"
    assert ack["batch_hash"] == "hash-1"
    assert ack["status"] == "committed"


def _observation(
    role="owner_of_this_agent", *, observation_id="o1", text="original"
):
    return {
        "observation_id": observation_id,
        "platform_message_id": "m1",
        "verified_actor": {
            "actor_id": "u1",
            "display_name": "User",
            "role": role,
            "actor_kind": "human",
            "verified_by": "golem",
            "identity_epoch": "1",
        },
        "addressing": {"self": True},
        "reply_context": {},
        "content": {"type": "text", "text": text},
    }


@pytest.mark.asyncio
async def test_descriptor_is_the_only_projection_quota_source():
    transport = _transport()
    transport._observation_v2_requested = True
    transport._descriptor_ready = None
    transport._handshake_succeeded = False
    descriptor = _v2_descriptor(
        recent_raw_messages=7,
        max_projection_tokens=321,
    )
    await transport._handle_frame(json.dumps(
        {"type": "descriptor", "descriptor": json.loads(descriptor.to_json())}
    ))
    assert transport._observation_v2_enabled is True
    assert transport._observation_projection_limit == 7
    assert transport._observation_projection_tokens == 321


def test_projection_is_api_only_and_transcript_keeps_current_envelope():
    current = "[Relay identity envelope]\n{\"observation_id\": \"current\"}\n[Message text]\nnow"
    historical = "[Relay identity envelope]\n{\"observation_id\": \"old\"}\n[Message text]\nbefore"
    event = _event_from_wire(
        {
            "text": current,
            "relay_invocation_id": "invoke-1",
            "source": {"platform": "relay", "chat_id": "room"},
            "context": [{"text": historical, "source": {"user_id": "u-old"}}],
        }
    )
    api_text = f"{event.channel_context}\n\n[New message]\n{event.text}"
    clean_api, clean_transcript, _ = _clean_api_and_transcript_user_text(
        event, api_text, tz=timezone.utc
    )
    assert historical in clean_api
    assert clean_transcript == current
    assert historical not in clean_transcript


@pytest.mark.asyncio
async def test_zero_projection_quota_skips_projection_query():
    historical = _observation(observation_id="old", text="shadow")
    store = _Store(_observation(), status="completed", projection=[historical])
    transport = _transport(store)
    transport._observation_projection_limit = 0
    transport._observation_projection_tokens = 0
    await transport._dispatch_claimed_invocation(
        {
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 2,
            "agent_session": {"platform": "relay", "chat_id": "room"},
        },
        "invoke-1",
        {"dispatch_token": "lease-1", "dispatch_generation": 1},
    )
    assert store.projection_calls == []
    event = transport._inbound.await_args.args[0]
    assert event.channel_context is None


@pytest.mark.asyncio
async def test_invoke_maps_media_and_owner_trusted_command():
    store = _Store(_observation(), status="completed")
    transport = _transport(store)
    await transport._dispatch_claimed_invocation(
        {
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 1,
            "trigger_kind": "control",
            "trusted_command": "/reset",
            "agent_session": {"platform": "relay", "chat_id": "room", "chat_type": "group"},
            "media": [{"kind": "image"}],
            "media_urls": ["file:///tmp/image.png"],
        },
        "invoke-1",
        {"dispatch_token": "lease-1", "dispatch_generation": 1},
    )
    event = transport._inbound.await_args.args[0]
    assert event.text == "/reset"
    assert event.message_type is MessageType.PHOTO
    assert event.media_urls == ["file:///tmp/image.png"]
    assert event.source.relay_trigger_kind == "control"


@pytest.mark.asyncio
async def test_participant_trusted_command_is_rejected():
    store = _Store(_observation("participant_not_owner"), status="completed")
    transport = _transport(store)
    await transport._dispatch_claimed_invocation(
        {
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 1,
            "trusted_command": "/reset",
            "agent_session": {"platform": "relay", "chat_id": "room"},
        },
        "invoke-1",
        {"dispatch_token": "lease-1", "dispatch_generation": 1},
    )
    transport._inbound.assert_not_awaited()
    assert store.releases
    terminated = transport._send.await_args.args[0]
    assert terminated["type"] == "run_terminated_v1"
    assert terminated["terminal_state"] == "failed"


@pytest.mark.asyncio
async def test_observe_and_run_terminated_wait_for_processing_completion():
    store = _Store(_observation(), status="running")
    transport = _transport(store)
    processing_done = asyncio.Event()

    async def inbound(_event):
        await processing_done.wait()

    transport._inbound = AsyncMock(side_effect=inbound)
    task = asyncio.create_task(
        transport._dispatch_claimed_invocation(
            {
                "conversation_id": "c1",
                "current_observation_id": "o1",
                "required_context_seq": 1,
                "agent_session": {"platform": "relay", "chat_id": "room"},
            },
            "invoke-1",
            {"dispatch_token": "lease-1", "dispatch_generation": 1},
        )
    )
    await asyncio.sleep(0)
    transport._request_response.assert_not_awaited()
    transport._send.assert_not_awaited()
    processing_done.set()
    await task
    committed = transport._request_response.await_args.args[0]
    assert committed["result_kind"] == "observe"
    terminated = transport._send.await_args.args[0]
    assert terminated["type"] == "run_terminated_v1"
    assert terminated["terminal_state"] == "completed"


@pytest.mark.asyncio
async def test_required_reply_without_terminal_result_fails_instead_of_observing():
    store = _Store(_observation(), status="running")
    transport = _transport(store)
    await transport._dispatch_claimed_invocation(
        {
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 1,
            "trigger_kind": "explicit",
            "require_visible_reply": True,
            "agent_session": {"platform": "relay", "chat_id": "room"},
        },
        "invoke-1",
        {"dispatch_token": "lease-1", "dispatch_generation": 1},
    )
    transport._request_response.assert_not_awaited()
    assert store.proposals == []
    assert store.releases
    assert "without a terminal result" in store.releases[0][-1]
    terminated = transport._send.await_args.args[0]
    assert terminated["type"] == "run_terminated_v1"
    assert terminated["terminal_state"] == "failed"


@pytest.mark.asyncio
async def test_lease_loss_cancels_dispatch_and_suppresses_stale_termination(monkeypatch):
    class LostStore(_Store):
        def renew_relay_invocation_claim(self, *args, **kwargs):
            return "lost"

        def release_relay_invocation_claim(self, *args):
            self.releases.append(args)
            return False

    store = LostStore(_observation(), status="running")
    transport = _transport(store)
    inbound_cancelled = asyncio.Event()

    async def inbound(_event):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            inbound_cancelled.set()
            raise

    transport._inbound = AsyncMock(side_effect=inbound)
    monkeypatch.setattr(ws_transport_module, "_INVOCATION_LEASE_RENEW_INTERVAL_S", 0.01)
    await transport._dispatch_claimed_invocation(
        {
            "conversation_id": "c1",
            "current_observation_id": "o1",
            "required_context_seq": 1,
            "agent_session": {"platform": "relay", "chat_id": "room"},
        },
        "invoke-1",
        {"dispatch_token": "old-lease", "dispatch_generation": 1},
    )
    assert inbound_cancelled.is_set()
    transport._request_response.assert_not_awaited()
    transport._send.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_dispatch_reports_cancelled_terminal_state():
    store = _Store(_observation(), status="running")
    transport = _transport(store)
    started = asyncio.Event()

    async def inbound(_event):
        started.set()
        await asyncio.Future()

    transport._inbound = AsyncMock(side_effect=inbound)
    task = asyncio.create_task(
        transport._dispatch_claimed_invocation(
            {
                "conversation_id": "c1",
                "current_observation_id": "o1",
                "required_context_seq": 1,
                "agent_session": {"platform": "relay", "chat_id": "room"},
            },
            "invoke-1",
            {"dispatch_token": "lease-1", "dispatch_generation": 1},
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.releases
    terminated = transport._send.await_args.args[0]
    assert terminated["type"] == "run_terminated_v1"
    assert terminated["terminal_state"] == "cancelled"


@pytest.mark.asyncio
async def test_adapter_bridge_cancellation_cancels_real_session_task():
    adapter = RelayAdapter(PlatformConfig(), _descriptor())
    adapter.handle_message = AsyncMock()
    adapter.cancel_session_processing = AsyncMock()
    event = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=adapter.platform,
            chat_id="room-1",
            chat_type="group",
            relay_invocation_id="invoke-1",
        ),
    )
    task = asyncio.create_task(adapter._on_inbound(event))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    adapter.cancel_session_processing.assert_awaited_once()
