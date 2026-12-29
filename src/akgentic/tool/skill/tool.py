"""``SkillTool``: the agent knows the list of its skills, and opens one when it needs it.

The skills come from the library store, or from the card's own list when it has one.
``use_skill`` returns the content itself, because the model needs it for the answer it is
writing. The card does not record what was opened: the conversation holds it, and after a
compaction the model opens the skill again.
"""

from __future__ import annotations

from collections.abc import Callable
from inspect import cleandoc
from typing import Any, cast

from pydantic import Field, PrivateAttr, model_validator

from akgentic.core.utils import SerializableBaseModel
from akgentic.tool.core import (
    COMMAND,
    LLM_CONTEXT,
    SYSTEM_PROMPT,
    TOOL_CALL,
    BaseToolParam,
    Channels,
    ContextState,
    ToolCard,
    _resolve,
)
from akgentic.tool.core.observer import ToolObserver
from akgentic.tool.errors import RetriableError
from akgentic.tool.library import SkillRecord
from akgentic.tool.library.cards import (
    LibraryAccess,
    ScopeId,
    answer,
    log_failure,
    open_library,
    refuse_repeated_names,
)

from .state import SkillsState

MENU_HEADER = (
    "**Skills available to you.** Call use_skill(name) before producing work of a kind "
    "named below, even when you already know how. Match on the act, not the topic."
)
"""Imperative, and in the system prompt. Measured: with an informational header, or with the
obligation in ``use_skill``'s description only, the model does the work without opening a skill.
"""

STORE_FAILED = (
    "The skill library does not answer, so nothing was read. Continue without it, and do not try "
    "again now."
)


class SkillEntry(SerializableBaseModel):
    """One skill: a handle, the line that advertises it, and the body itself.

    Attributes:
        name: The handle the model passes to ``use_skill``, e.g. ``"refund-policy"``.
        description: The one line that goes in the menu. It is the only thing the model
            sees until it asks, so a description that undersells its skill means the
            skill is never used and nothing surfaces that.
        content: The body, delivered on demand. It never reaches the prefix, so its size
            costs nothing until a conversation actually needs it.
    """

    name: str = Field(min_length=1, description="Handle the model passes to use_skill.")
    description: str = Field(min_length=1, description="One-line summary shown in the menu.")
    content: str = Field(min_length=1, description="Full instructions, delivered on demand.")


class Skills(BaseToolParam):
    """The library this card advertises, and the channels it reaches.

    Attributes:
        skills: The entries, in the order they should appear in the menu. Names are
            unique within one library — a duplicate raises here, at validation, rather
            than at call time, because the second entry could never be reached.
        expose: All three channels by default. Each carries what it is good at: the menu
            in the cached prefix, the body on demand, and the same menu behind a command
            a human can call.
    """

    skills: list[SkillEntry] = []
    expose: set[Channels] = {SYSTEM_PROMPT, TOOL_CALL, COMMAND}

    @model_validator(mode="after")
    def _reject_duplicate_names(self) -> Skills:
        """Reject a name claimed twice.

        Returns:
            Self, unchanged.

        Raises:
            ValueError: If two entries share a name. The message names the duplicate.
        """
        seen: set[str] = set()
        for entry in self.skills:
            if entry.name in seen:
                raise ValueError(
                    f"Duplicate skill name '{entry.name}'. Skill names must be unique "
                    "within one card — a second entry under the same name could never "
                    "be reached by use_skill."
                )
            seen.add(entry.name)
        return self


def _render_menu(params: Skills) -> str:
    lines = [MENU_HEADER]
    lines.extend(f"{entry.name} — {entry.description}" for entry in params.skills)
    return "\n".join(lines)


def _read_entry(params: Skills, name: str) -> str:
    entries = {entry.name: entry for entry in params.skills}
    if name not in entries:
        raise RetriableError(f"Unknown skill '{name}'. Available skills: {', '.join(entries)}.")
    return f"{name}\n\n{entries[name].content}"


class SkillMenu(BaseToolParam):
    """The list of skills: its header in the system prompt, the list in the agent's context,
    and the command ``/skills``.
    """

    expose: set[Channels] = {SYSTEM_PROMPT, LLM_CONTEXT, COMMAND}


class UseSkill(BaseToolParam):
    """Open a skill."""


class SkillTool(ToolCard):
    """The skills of a team's user, and those shared with everyone.

    Attributes:
        scope_ids: The scope ids whose skills this agent sees.
        scope_metadata_keys: The team's metadata fields, from general to precise.
        max_skills: How many skills are listed at most, the most precise first.
        skills: The list the agent reads.
        use_skill: Open a skill, listed or not.
        param: The card's own list. When it is not empty, the store and the fields above are
            not used. ``False`` switches the card off.
    """

    scope_ids: list[ScopeId] = []
    scope_metadata_keys: list[str] = []
    max_skills: int = Field(default=30, ge=1)

    skills: SkillMenu | bool = True
    use_skill: UseSkill | bool = True

    param: Skills | bool = True

    _access: LibraryAccess | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _reject_repeated_names(self) -> SkillTool:
        refuse_repeated_names(self.scope_ids, self.scope_metadata_keys)
        return self

    def observer(self, observer: ToolObserver) -> SkillTool:
        """Attach the observer, and open the library unless the card has its own list."""
        super().observer(observer)
        self._access = None  # a refused binding leaves nothing behind
        if self._own_list() is None:
            self._access = open_library(
                "SkillTool",
                observer,
                scope_ids=self.scope_ids,
                metadata_keys=self.scope_metadata_keys,
            )
        return self

    def _own_list(self) -> Skills | None:
        """Return what the card uses instead of the store: its list, or nothing if it is off."""
        if self.param is False:
            return Skills(expose=set())
        return self.param if isinstance(self.param, Skills) and self.param.skills else None

    # --- What the card offers ---

    def get_system_prompts(self) -> list[Callable[..., Any]]:
        """Return the header of the list. It is empty without a store."""
        if own := self._own_list():
            exposed = SYSTEM_PROMPT in own.expose
            return [self._menu_factory(own, lambda: _render_menu(own))] if exposed else []
        params = _resolve(self.skills, SkillMenu, SYSTEM_PROMPT)
        header = MENU_HEADER if self._access else ""
        return [self._menu_factory(params, lambda: header)] if params else []

    def get_context_states(self) -> list[Callable[[], ContextState | None]]:
        """Return the list of skills, for the agent's context."""
        access = self._access
        if access is None or not _resolve(self.skills, SkillMenu, LLM_CONTEXT):
            return []

        def skills() -> ContextState | None:
            try:
                return self._select(access)
            except Exception as error:
                log_failure("skills", error)
                return None

        return [skills]

    def get_commands(self) -> dict[type[BaseToolParam], Callable[..., Any]]:
        """Return ``skills``, which shows a person the same list."""
        if own := self._own_list():
            exposed = COMMAND in own.expose
            return {Skills: self._menu_factory(own, lambda: _render_menu(own))} if exposed else {}
        access = self._access
        params = _resolve(self.skills, SkillMenu, COMMAND)
        if access is None or params is None:
            return {}

        def render() -> str:
            return self._select(access).render_full() or "No skills."

        return {
            SkillMenu: self._menu_factory(params, lambda: answer("skills", render, STORE_FAILED))
        }

    def get_tools(self) -> list[Callable[..., Any]]:
        """Return ``use_skill``."""
        if own := self._own_list():
            exposed = TOOL_CALL in own.expose
            return [self._use_skill_factory(own, lambda n: _read_entry(own, n))] if exposed else []
        access = self._access
        params = _resolve(self.use_skill, UseSkill, TOOL_CALL)
        if access is None or params is None:
            return []

        def read(name: str) -> str:
            return answer("use_skill", lambda: self._read(access, name), STORE_FAILED)

        return [self._use_skill_factory(params, read)]

    def _menu_factory(self, params: BaseToolParam, render: Callable[[], str]) -> Callable[..., Any]:
        """Name and document *render*.

        pydantic-ai saves the ``__qualname__`` of ``skills`` in the history, and uses it to
        fill the prompt when a team is resumed. Do not rename or move either function.
        """

        def skills() -> str:
            """List the skills available, one line each."""
            return render()

        skills.__doc__ = params.format_docstring(skills.__doc__)
        return skills

    def _use_skill_factory(
        self, params: BaseToolParam, read: Callable[[str], str]
    ) -> Callable[..., Any]:
        def use_skill(name: str) -> str:
            """Load a skill's full instructions.

            Call this when the menu names a skill for the act you are about to
            perform.

            Args:
                name: The skill's name, exactly as the menu spells it.

            Returns:
                The skill's name, a blank line, and its full instructions.

            Raises:
                RetriableError: If no skill goes by that name. The message lists the
                    names that do.
            """
            return read(name)

        use_skill.__doc__ = params.format_docstring(cleandoc(use_skill.__doc__ or ""))
        return use_skill

    # --- What the store holds ---

    def _select(self, access: LibraryAccess) -> SkillsState:
        caller = access.caller
        return SkillsState.of(
            access.library.select_skills(caller.author.user_id, caller.match, limit=self.max_skills)
        )

    def _read(self, access: LibraryAccess, name: str) -> str:
        caller = access.caller
        found = access.library.select_skills(caller.author.user_id, caller.match, limit=None).skills
        for skill in found:
            if skill.name == name:
                record = cast(SkillRecord, access.library.get(skill.id, caller))
                return f"{record.name}\n\n{record.content}"
        names = ", ".join(skill.name for skill in found[: self.max_skills])
        known = f"Your skills: {names}." if names else "You have none."
        raise RetriableError(f"No skill is named '{name}'. {known}")
