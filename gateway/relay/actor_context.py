"""Per-turn Relay V2 actor authority, isolated across concurrent runs."""

from contextvars import ContextVar, Token
from typing import Any, Dict, Optional

_ACTOR: ContextVar[Optional[Dict[str, Any]]] = ContextVar("relay_verified_actor", default=None)
_INVOCATION_ID: ContextVar[Optional[str]] = ContextVar("relay_invocation_id", default=None)
_DISPATCH_TOKEN: ContextVar[Optional[str]] = ContextVar("relay_dispatch_token", default=None)
_DISPATCH_GENERATION: ContextVar[Optional[int]] = ContextVar(
    "relay_dispatch_generation", default=None
)
_UNSET = object()


def set_verified_actor(
    actor: Optional[Dict[str, Any]],
    invocation_id: Optional[str] = None,
    dispatch_token: Any = _UNSET,
    dispatch_generation: Any = _UNSET,
) -> tuple[Token, Token, Token, Token]:
    """Bind Relay authority and, when supplied, the durable dispatch fence.

    The dispatch values deliberately default to *preserve the current context*
    rather than clearing it.  ``GatewayRunner._run_agent`` re-binds the actor
    from ``SessionSource`` inside the task spawned by the adapter; preserving
    here keeps the claim inherited from the invocation dispatcher attached to
    every final outbound action without putting the secret token on the event.
    """
    next_dispatch_token = (
        _DISPATCH_TOKEN.get()
        if dispatch_token is _UNSET
        else (str(dispatch_token) if dispatch_token else None)
    )
    if dispatch_generation is _UNSET:
        next_dispatch_generation = _DISPATCH_GENERATION.get()
    else:
        try:
            next_dispatch_generation = int(dispatch_generation)
        except (TypeError, ValueError):
            next_dispatch_generation = None
    return (
        _ACTOR.set(dict(actor) if isinstance(actor, dict) else None),
        _INVOCATION_ID.set(str(invocation_id) if invocation_id else None),
        _DISPATCH_TOKEN.set(next_dispatch_token),
        _DISPATCH_GENERATION.set(next_dispatch_generation),
    )


def reset_verified_actor(token: tuple[Token, Token, Token, Token]) -> None:
    _ACTOR.reset(token[0])
    _INVOCATION_ID.reset(token[1])
    _DISPATCH_TOKEN.reset(token[2])
    _DISPATCH_GENERATION.reset(token[3])


def current_verified_actor() -> Optional[Dict[str, Any]]:
    actor = _ACTOR.get()
    return dict(actor) if actor is not None else None


def current_actor_is_participant() -> bool:
    actor = _ACTOR.get()
    return bool(actor and actor.get("role") == "participant_not_owner")


def current_invocation_id() -> Optional[str]:
    return _INVOCATION_ID.get()


def current_dispatch_claim() -> tuple[Optional[str], Optional[int]]:
    """Return the task-local token/generation required for terminal CAS."""
    return _DISPATCH_TOKEN.get(), _DISPATCH_GENERATION.get()
