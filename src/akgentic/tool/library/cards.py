"""What ``MemoryTool`` and ``SkillTool`` share: their binding to the store, and its failures."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, cast

from pydantic import StringConstraints

from akgentic.core.orchestrator import Orchestrator
from akgentic.tool.core.metadata_key import join_metadata_key
from akgentic.tool.core.observer import ActorToolObserver, ToolObserver
from akgentic.tool.errors import RetriableError

from .library import Library
from .models import (
    ANONYMOUS_USER,
    SCOPE_ID_PATTERN,
    SHARED_SCOPE,
    Author,
    Caller,
    MetadataValue,
    Scope,
    ScopeMatch,
)
from .store import get_library_store

logger = logging.getLogger(__name__)

ScopeId = Annotated[str, StringConstraints(pattern=SCOPE_ID_PATTERN)]


@dataclass(frozen=True)
class LibraryAccess:
    """The library as one agent reaches it. These are plain values: none holds the agent."""

    library: Library
    caller: Caller
    metadata: list[MetadataValue]


def open_library(
    card: str, observer: ToolObserver, *, scope_ids: list[str], metadata_keys: list[str]
) -> LibraryAccess | None:
    """Read the store, the user and the team's metadata once. ``None`` without a store.

    Raises:
        ValueError: If the team has no value for a metadata key, or if its user id is
            empty or is the reserved name of the shared records.
    """
    store = get_library_store()
    if store is None:
        logger.warning("%s: no library store is registered, so it offers nothing.", card)
        return None

    actor = cast(ActorToolObserver, observer)
    user_id = ANONYMOUS_USER if actor.user_id is None else actor.user_id
    if user_id in ("", SHARED_SCOPE):
        raise ValueError(f"'{user_id}' is not a user")
    metadata = _read_metadata(card, actor, metadata_keys) if metadata_keys else []
    levels = [metadata[: n + 1] for n in range(len(metadata))]
    caller = Caller(
        author=Author(user_id=user_id, team_id=actor.team_id, agent=actor.myAddress.name),
        match=ScopeMatch(
            scope_ids=scope_ids,
            metadata_keys=[Scope(metadata=level).metadata_key for level in levels],
        ),
    )
    return LibraryAccess(Library(store), caller, metadata)


def _read_metadata(card: str, actor: ActorToolObserver, keys: list[str]) -> list[MetadataValue]:
    if actor.orchestrator is None:
        raise ValueError(f"{card} requires access to the orchestrator.")
    metadata = actor.proxy_ask(actor.orchestrator, Orchestrator).get_metadata()
    join_metadata_key(keys, metadata, setting="scope_metadata_keys")  # for its refusals
    return [MetadataValue(key=key, value=str(getattr(metadata, key))) for key in keys]


def refuse_repeated_names(scope_ids: list[str], metadata_keys: list[str]) -> None:
    """Raise a ``ValueError`` when a card names a condition twice."""
    names = [*scope_ids, *metadata_keys]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(
            f"scope_ids and scope_metadata_keys name {quoted(repeated)} more than once"
        )


def answer(operation: str, act: Callable[[], str], failed: str) -> str:
    """Return the text of *act*, or *failed* when the store fails. A refusal goes through."""
    try:
        return act()
    except RetriableError:
        raise
    except Exception as error:
        log_failure(operation, error)
        return failed


def log_failure(operation: str, error: Exception) -> None:
    """Log the type only: the message can hold a password or another user's text."""
    logger.warning("The library store failed during %s: %s", operation, type(error).__name__)


def quoted(names: list[str]) -> str:
    """Return *names* in quotes, separated by commas."""
    return ", ".join(f"'{name}'" for name in names)
