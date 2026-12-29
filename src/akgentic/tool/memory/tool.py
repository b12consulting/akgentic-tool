"""``MemoryTool``: an agent keeps short notes for its user's later teams.

``Library`` holds every rule on the records. This card gives it the user, the
conditions the agent meets and the tags, and puts the answers into words.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from inspect import cleandoc
from typing import Annotated, Any

from pydantic import Field, PrivateAttr, StringConstraints, model_validator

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
from akgentic.tool.core.observer import ToolObserver
from akgentic.tool.errors import RetriableError
from akgentic.tool.library import MemoryRecord, RecordNotFoundError, Scope
from akgentic.tool.library.cards import (
    LibraryAccess,
    ScopeId,
    answer,
    log_failure,
    open_library,
    quoted,
    refuse_repeated_names,
)
from akgentic.tool.library.library import MAX_TEXT

from .state import MemoriesState, MemoryRow, left_out_line, scope_names

STORE_FAILED = (
    "The memory store does not answer. Nothing was read, and a change may not have been saved. "
    "Continue without it, and do not try again now."
)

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

    _access: LibraryAccess | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _reject_repeated_names(self) -> MemoryTool:
        refuse_repeated_names(self.scope_ids, self.scope_metadata_keys)
        return self

    def observer(self, observer: ToolObserver) -> MemoryTool:
        """Attach the observer, and open the library as its agent reaches it."""
        super().observer(observer)
        self._access = None  # a refused binding leaves nothing behind
        self._access = open_library(
            "MemoryTool",
            observer,
            scope_ids=self.scope_ids,
            metadata_keys=self.scope_metadata_keys,
        )
        return self

    # --- What the card offers ---

    def get_context_states(self) -> list[Callable[[], ContextState | None]]:
        """Return the list of memories, for the agent's context."""
        access = self._access
        if access is None or not _resolve(self.memories, Memories, LLM_CONTEXT):
            return []

        def memories() -> ContextState | None:
            try:
                return self._select(access)
            except Exception as error:
                log_failure("memories", error)
                return None

        return [memories]

    def get_commands(self) -> dict[type[BaseToolParam], Callable[..., Any]]:
        """Return ``memories``, which shows a person the same list."""
        access = self._access
        params = _resolve(self.memories, Memories, COMMAND)
        if access is None or params is None:
            return {}

        def memories() -> str:
            """List the memories this agent has in its context."""
            return _answer("memories", lambda: self._select(access).render_full() or "No memories.")

        memories.__doc__ = params.format_docstring(memories.__doc__)
        return {Memories: memories}

    def get_tools(self) -> list[Callable[..., Any]]:
        """Return ``remember``, ``forget`` and ``recall``, as far as the card enables them."""
        access = self._access
        if access is None:
            return []
        tools: list[Callable[..., Any]] = []
        if remember := _resolve(self.remember, Remember, TOOL_CALL):
            tools.append(self._remember_factory(access, remember))
        if forget := _resolve(self.forget, Forget, TOOL_CALL):
            tools.append(self._forget_factory(access, forget))
        if self.allow_new_tags and self.tags and _resolve(self.memories, Memories):
            tools.append(self._recall_factory(access))
        return tools

    def _remember_factory(self, access: LibraryAccess, params: Remember) -> Callable[..., Any]:
        def remember(
            text: str,
            applies_to: list[str],
            tag: str | None = None,
            replaces: uuid.UUID | None = None,
        ) -> str:
            return _answer("remember", lambda: self._save(access, text, applies_to, tag, replaces))

        def remember_everywhere(
            text: str, tag: str | None = None, replaces: uuid.UUID | None = None
        ) -> str:
            return _answer("remember", lambda: self._save(access, text, None, tag, replaces))

        tool: Callable[..., Any] = remember if self._scope_names() else remember_everywhere
        tool.__name__ = "remember"
        tool.__doc__ = params.format_docstring(self._remember_docstring())
        return tool

    def _forget_factory(self, access: LibraryAccess, params: Forget) -> Callable[..., Any]:
        def forget(id: uuid.UUID) -> str:
            """Delete one of your memories, when it is wrong or no longer useful.

            Args:
                id: The memory's id, as your memories show it.
            """
            return _answer("forget", lambda: self._delete(access, id))

        forget.__doc__ = params.format_docstring(cleandoc(forget.__doc__ or ""))
        return forget

    def _recall_factory(self, access: LibraryAccess) -> Callable[..., Any]:
        def recall(tag: str) -> str:
            """Read the memories of a tag that is not in your context.

            Args:
                tag: One of the other tags that your memories name.
            """
            return _answer("recall", lambda: self._read_tag(access, _clean_tag(tag)))

        return recall

    # --- What the tools do ---

    def _select(self, access: LibraryAccess) -> MemoriesState:
        selection = access.library.select_memories(
            access.caller.author.user_id,
            access.caller.match,
            tags=self.tags,
            limit=self.max_memories,
        )
        return MemoriesState.of(selection, with_other_tags=self.allow_new_tags)

    def _read_tag(self, access: LibraryAccess, tag: str) -> str:
        found = access.library.select_memories(
            access.caller.author.user_id,
            access.caller.match,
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
        self,
        access: LibraryAccess,
        text: str,
        applies_to: list[str] | None,
        tag: str | None,
        replaces: uuid.UUID | None,
    ) -> str:
        """Create or replace a memory. ``None`` keeps what the replaced one has."""
        changes: dict[str, object] = {"text": text}
        if applies_to is not None:
            changes["scope"] = self._scope(access, applies_to)
        if cleaned := _clean_tag(tag or ""):
            self._check_tag(cleaned)
            changes["tag"] = cleaned

        if replaces is None:
            author = access.caller.author
            blank = MemoryRecord(owner=author.user_id, author=author, text=text)
            saved = access.library.create(blank.model_copy(update=changes), access.caller)
            return f"Saved as [{saved.id}]. It applies to: {_applies_to(saved.scope)}."

        current = access.library.get(replaces, access.caller)
        if not isinstance(current, MemoryRecord):
            raise RecordNotFoundError(f"The record {replaces} does not exist.")
        new = access.library.update(
            current.model_copy(update=changes), access.caller, expected_version=current.version
        )
        before, now = _applies_to(current.scope), _applies_to(new.scope)
        answer = f"Replaced [{new.id}]. It applies to: {now}."
        return answer if now == before else f"{answer} Before: {before}."

    def _delete(self, access: LibraryAccess, record_id: uuid.UUID) -> str:
        access.library.delete(record_id, access.caller)
        return f"Forgotten [{record_id}]. Your user can restore it."

    def _scope(self, access: LibraryAccess, applies_to: list[str]) -> Scope:
        """Turn the names the model gives into conditions, with the team's values."""
        names = set(applies_to)
        scope_ids = names.intersection(self.scope_ids)
        if not names.issubset(self._scope_names()) or len(scope_ids) > 1:
            raise RetriableError(f"applies_to accepts {self._applies_to_rule()}.")
        keys = self.scope_metadata_keys
        depth = max((keys.index(name) + 1 for name in names - scope_ids), default=0)
        return Scope(scope_id=next(iter(scope_ids), ""), metadata=access.metadata[:depth])

    def _check_tag(self, tag: str) -> None:
        if not self.allow_new_tags and tag not in self.tags:
            allowed = f"Allowed: {quoted(self.tags)}." if self.tags else "Leave the tag out."
            raise RetriableError(f"The tag '{tag}' is not allowed. {allowed}")

    # --- What the model is told ---

    def _scope_names(self) -> list[str]:
        return [*self.scope_ids, *self.scope_metadata_keys]

    def _applies_to_rule(self) -> str:
        parts = []
        if self.scope_ids:
            parts.append(f"at most one of {quoted(self.scope_ids)}")
        if keys := self.scope_metadata_keys:
            order = ", where a later one includes those before it" if len(keys) > 1 else ""
            parts.append(f"one of {quoted(keys)}{order}")
        return ", and ".join(parts)

    def _tag_rule(self) -> str:
        if self.allow_new_tags:
            known = f" Use one of {quoted(self.tags)} if it fits." if self.tags else ""
            return f"An optional topic.{known} Reuse a tag you know before inventing one."
        if self.tags:
            return f"An optional topic, one of {quoted(self.tags)}."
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
    return answer(operation, act, STORE_FAILED)


def _applies_to(scope: Scope) -> str:
    return ", ".join(scope_names(scope)) or "always"


def _clean_tag(tag: str) -> str:
    return tag.strip().lower()
