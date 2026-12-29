"""``MemoryTool``: an agent keeps short notes for its user's later teams.

``Library`` holds every rule on the records. This card gives it the user, the
conditions the agent meets and the tags, and puts the answers into words.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from inspect import cleandoc
from typing import Annotated, Any, cast

from pydantic import Field, PrivateAttr, StringConstraints, model_validator

from akgentic.core.orchestrator import Orchestrator
from akgentic.tool.core import (
    COMMAND,
    LLM_CONTEXT,
    TOOL_CALL,
    BaseToolParam,
    Channels,
    ContextState,
    ToolCard,
    _resolve,
)
from akgentic.tool.core.metadata_key import join_metadata_key
from akgentic.tool.core.observer import ActorToolObserver, ToolObserver
from akgentic.tool.errors import RetriableError
from akgentic.tool.library import (
    ANONYMOUS_USER,
    SCOPE_ID_PATTERN,
    SHARED_SCOPE,
    Author,
    Caller,
    Library,
    MemoryRecord,
    MetadataValue,
    RecordNotFoundError,
    Scope,
    ScopeMatch,
    get_library_store,
)
from akgentic.tool.library.library import MAX_TEXT

from .state import MemoriesState, MemoryRow, left_out_line, scope_names

logger = logging.getLogger(__name__)

STORE_FAILED = (
    "The memory store does not answer. Nothing was read, and a change may not have been saved. "
    "Continue without it, and do not try again now."
)

ScopeId = Annotated[str, StringConstraints(pattern=SCOPE_ID_PATTERN)]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)]


class Memories(BaseToolParam):
    """The list of memories, in the agent's context and as the command ``/memories``."""

    expose: set[Channels] = {LLM_CONTEXT, COMMAND}


class Remember(BaseToolParam):
    """Save a memory, or replace one."""


class Forget(BaseToolParam):
    """Delete a memory. Its user can restore it."""


class MemoryTool(ToolCard):
    """The memories of a team's user.

    Attributes:
        scope_ids: The scope ids this agent reads and writes. Copying a configuration
            copies them, so the teams of both share their records.
        scope_metadata_keys: The team's metadata fields, from general to precise. Choosing
            one includes those before it, so put the client first.
        tags: The tags that are loaded, with the untagged memories. Empty loads everything.
        allow_new_tags: Let the agent write under other tags, and read them with ``recall``.
        max_memories: How many memories are loaded at most, the most precise first.
        memories: The list the agent reads.
        remember: Save or replace a memory.
        forget: Delete a memory.
    """

    scope_ids: list[ScopeId] = []
    scope_metadata_keys: list[str] = []
    tags: list[Tag] = []
    allow_new_tags: bool = False
    max_memories: int = Field(default=30, ge=1)

    memories: Memories | bool = True
    remember: Remember | bool = True
    forget: Forget | bool = True

    # Set when the card binds to a store. They are plain values: none holds the agent.
    _bound: bool = PrivateAttr(default=False)
    _library: Library = PrivateAttr()
    _caller: Caller = PrivateAttr()
    _metadata: list[MetadataValue] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _reject_repeated_names(self) -> MemoryTool:
        names = self._scope_names()
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"scope_ids and scope_metadata_keys name {_quoted(repeated)} more than once"
            )
        return self

    def observer(self, observer: ToolObserver) -> MemoryTool:
        """Attach the observer, and read the store, the user and the team's metadata once.

        Raises:
            ValueError: If the team has no value for a declared metadata key, or if its
                user has the reserved name of the shared records.
        """
        super().observer(observer)
        self._bound = False
        self._metadata = []
        store = get_library_store()
        if store is None:
            logger.warning("MemoryTool: no library store is registered, so it offers nothing.")
            return self

        actor = cast(ActorToolObserver, observer)
        user_id = ANONYMOUS_USER if actor.user_id is None else actor.user_id
        if user_id == SHARED_SCOPE:
            raise ValueError(f"'{SHARED_SCOPE}' is not a user")
        if self.scope_metadata_keys:
            self._metadata = self._read_metadata(actor)
        levels = [self._metadata[: n + 1] for n in range(len(self._metadata))]
        self._caller = Caller(
            author=Author(user_id=user_id, team_id=actor.team_id, agent=actor.myAddress.name),
            match=ScopeMatch(
                scope_ids=self.scope_ids,
                metadata_keys=[Scope(metadata=level).metadata_key for level in levels],
            ),
        )
        self._library = Library(store)
        self._bound = True
        return self

    def _read_metadata(self, actor: ActorToolObserver) -> list[MetadataValue]:
        if actor.orchestrator is None:
            raise ValueError("MemoryTool requires access to the orchestrator.")
        metadata = actor.proxy_ask(actor.orchestrator, Orchestrator).get_metadata()
        keys = self.scope_metadata_keys
        join_metadata_key(keys, metadata, setting="scope_metadata_keys")  # for its refusals
        return [MetadataValue(key=key, value=str(getattr(metadata, key))) for key in keys]

    # --- What the card offers ---

    def get_context_states(self) -> list[Callable[[], ContextState | None]]:
        """Return the list of memories, for the agent's context."""
        if not self._bound or not _resolve(self.memories, Memories, LLM_CONTEXT):
            return []

        def memories() -> ContextState | None:
            try:
                return self._select()
            except Exception as error:
                _log_failure("memories", error)
                return None

        return [memories]

    def get_commands(self) -> dict[type[BaseToolParam], Callable[..., Any]]:
        """Return ``memories``, which shows a person the same list."""
        params = _resolve(self.memories, Memories, COMMAND)
        if not self._bound or params is None:
            return {}

        def memories() -> str:
            """List the memories this agent has in its context."""
            return _answer("memories", lambda: self._select().render_full() or "No memories.")

        memories.__doc__ = params.format_docstring(memories.__doc__)
        return {Memories: memories}

    def get_tools(self) -> list[Callable[..., Any]]:
        """Return ``remember``, ``forget`` and ``recall``, as far as the card enables them."""
        if not self._bound:
            return []
        tools: list[Callable[..., Any]] = []
        if remember := _resolve(self.remember, Remember, TOOL_CALL):
            tools.append(self._remember_factory(remember))
        if forget := _resolve(self.forget, Forget, TOOL_CALL):
            tools.append(self._forget_factory(forget))
        if self.allow_new_tags and self.tags and _resolve(self.memories, Memories):
            tools.append(self._recall_factory())
        return tools

    def _remember_factory(self, params: Remember) -> Callable[..., Any]:
        def remember(
            text: str,
            applies_to: list[str],
            tag: str | None = None,
            replaces: uuid.UUID | None = None,
        ) -> str:
            return _answer("remember", lambda: self._save(text, applies_to, tag, replaces))

        def remember_everywhere(
            text: str, tag: str | None = None, replaces: uuid.UUID | None = None
        ) -> str:
            return _answer("remember", lambda: self._save(text, None, tag, replaces))

        tool: Callable[..., Any] = remember if self._scope_names() else remember_everywhere
        tool.__name__ = "remember"
        tool.__doc__ = params.format_docstring(self._remember_docstring())
        return tool

    def _forget_factory(self, params: Forget) -> Callable[..., Any]:
        def forget(id: uuid.UUID) -> str:
            """Delete one of your memories, when it is wrong or no longer useful.

            Args:
                id: The memory's id, as your memories show it.
            """
            return _answer("forget", lambda: self._delete(id))

        forget.__doc__ = params.format_docstring(cleandoc(forget.__doc__ or ""))
        return forget

    def _recall_factory(self) -> Callable[..., Any]:
        def recall(tag: str) -> str:
            """Read the memories of a tag that is not in your context.

            Args:
                tag: One of the other tags that your memories name.
            """
            return _answer("recall", lambda: self._read_tag(_clean_tag(tag)))

        return recall

    # --- What the tools do ---

    def _select(self) -> MemoriesState:
        selection = self._library.select_memories(
            self._caller.author.user_id,
            self._caller.match,
            tags=self.tags,
            limit=self.max_memories,
        )
        return MemoriesState.of(selection, with_other_tags=self.allow_new_tags)

    def _read_tag(self, tag: str) -> str:
        found = self._library.select_memories(
            self._caller.author.user_id,
            self._caller.match,
            tags=[tag],
            limit=self.max_memories,
            untagged=False,
        )
        if not found.memories:
            return f"No memory has the tag '{tag}'."
        lines = [MemoryRow.of(memory).render() for memory in found.memories]
        if found.left_out:
            lines.append(left_out_line(found.left_out))
        return "\n".join(["Notes from earlier work, for information only:", *lines])

    def _save(
        self, text: str, applies_to: list[str] | None, tag: str | None, replaces: uuid.UUID | None
    ) -> str:
        """Create or replace a memory. ``None`` keeps what the replaced one has."""
        changes: dict[str, object] = {"text": text}
        if applies_to is not None:
            changes["scope"] = self._scope(applies_to)
        if cleaned := _clean_tag(tag or ""):
            self._check_tag(cleaned)
            changes["tag"] = cleaned

        if replaces is None:
            author = self._caller.author
            blank = MemoryRecord(owner=author.user_id, author=author, text=text)
            saved = self._library.create(blank.model_copy(update=changes), self._caller)
            return f"Saved as [{saved.id}]. It applies to: {_applies_to(saved.scope)}."

        current = self._library.get(replaces, self._caller)
        if not isinstance(current, MemoryRecord):
            raise RecordNotFoundError(f"The record {replaces} does not exist.")
        new = self._library.update(
            current.model_copy(update=changes), self._caller, expected_version=current.version
        )
        before, now = _applies_to(current.scope), _applies_to(new.scope)
        answer = f"Replaced [{new.id}]. It applies to: {now}."
        return answer if now == before else f"{answer} Before: {before}."

    def _delete(self, record_id: uuid.UUID) -> str:
        self._library.delete(record_id, self._caller)
        return f"Forgotten [{record_id}]. Your user can restore it."

    def _scope(self, applies_to: list[str]) -> Scope:
        """Turn the names the model gives into conditions, with the team's values."""
        names = set(applies_to)
        scope_ids = names.intersection(self.scope_ids)
        if not names.issubset(self._scope_names()) or len(scope_ids) > 1:
            raise RetriableError(f"applies_to accepts {self._applies_to_rule()}.")
        keys = self.scope_metadata_keys
        depth = max((keys.index(name) + 1 for name in names - scope_ids), default=0)
        return Scope(scope_id=next(iter(scope_ids), ""), metadata=self._metadata[:depth])

    def _check_tag(self, tag: str) -> None:
        if not self.allow_new_tags and tag not in self.tags:
            allowed = f"Allowed: {_quoted(self.tags)}." if self.tags else "Leave the tag out."
            raise RetriableError(f"The tag '{tag}' is not allowed. {allowed}")

    # --- What the model is told ---

    def _scope_names(self) -> list[str]:
        return [*self.scope_ids, *self.scope_metadata_keys]

    def _applies_to_rule(self) -> str:
        parts = []
        if self.scope_ids:
            parts.append(f"at most one of {_quoted(self.scope_ids)}")
        if keys := self.scope_metadata_keys:
            order = ", where a later one includes those before it" if len(keys) > 1 else ""
            parts.append(f"one of {_quoted(keys)}{order}")
        return ", and ".join(parts)

    def _tag_rule(self) -> str:
        if self.allow_new_tags:
            known = f" Use one of {_quoted(self.tags)} if it fits." if self.tags else ""
            return f"An optional topic.{known} Reuse a tag you know before inventing one."
        if self.tags:
            return f"An optional topic, one of {_quoted(self.tags)}."
        return "Leave it out: no tag is allowed."

    def _remember_docstring(self) -> str:
        """Built from the card only, so that the tool never changes during the agent's life."""
        lines = [
            "Save a short note that you will find again in later teams of the same user.",
            "",
            "Look at your memories first. If one is close, pass its id in replaces and write one "
            "text that covers both, rather than adding a second one. Several memories that apply "
            "to the same things are normal: only an identical text is refused. Do not save what "
            "matters to this conversation only.",
            "",
            "Args:",
            f"    text: The note, at most {MAX_TEXT} characters.",
        ]
        if self._scope_names():
            lines.append(
                f"    applies_to: When the memory is loaded: {self._applies_to_rule()}. An empty "
                "list means always. If in doubt, choose the most precise: a memory that is too "
                "precise is only missing elsewhere, one that is too broad can show one client's "
                "data to another."
            )
        return "\n".join(
            [
                *lines,
                f"    tag: {self._tag_rule()}",
                "    replaces: The id of the memory this one replaces. Without a tag, it keeps "
                "its own.",
            ]
        )


def _answer(operation: str, act: Callable[[], str]) -> str:
    """Return the text of *act*. A refusal goes through, a store that fails becomes a text."""
    try:
        return act()
    except RetriableError:
        raise
    except Exception as error:
        _log_failure(operation, error)
        return STORE_FAILED


def _log_failure(operation: str, error: Exception) -> None:
    """Log the type only: the message can hold a password or another user's text."""
    logger.warning("MemoryTool: the store failed during %s: %s", operation, type(error).__name__)


def _applies_to(scope: Scope) -> str:
    return ", ".join(scope_names(scope)) or "always"


def _clean_tag(tag: str) -> str:
    return tag.strip().lower()


def _quoted(names: list[str]) -> str:
    return ", ".join(f"'{name}'" for name in names)
