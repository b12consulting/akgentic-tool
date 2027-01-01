"""``SkillTool``: the agent knows the list of its skills, and opens one when it needs it.

The skills come from the library store, or from the card's own list when it has one.
``use_skill`` returns the content itself, because the model needs it for the answer it is
writing. The card does not record what was opened: the conversation holds it, and after a
compaction the model opens the skill again.
"""

from __future__ import annotations

from collections.abc import Callable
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
from akgentic.tool.library import (
    SHARED_SCOPE,
    NameTakenError,
    RecordChangedError,
    SkillRecord,
    SkillSummary,
)
from akgentic.tool.library.cards import (
    LibraryAccess,
    ScopeId,
    answer,
    describe_scope,
    log_failure,
    open_library,
    refuse_repeated_names,
)
from akgentic.tool.library.library import MAX_CONTENT, MAX_DESCRIPTION, MAX_NAME

from .edits import SkillEdit, apply_edits, difference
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

WRITE_FAILED = (
    "The skill library does not answer, and the change may not have been saved. Continue without "
    "it, and do not try again now."
)

CREATE_DOCSTRING = f"""\
Save a procedure that you will find again in later teams of the same user.

Use it when you have worked out how to do a kind of task that will come back. Look at your
skills first. If one is close, improve that one rather than adding a second.

Args:
    name: A short name, such as refund-policy, at most {MAX_NAME} characters.
    description: One line, at most {MAX_DESCRIPTION} characters. It is all you see before you
        open the skill, so say for which work to open it.
    content: The full instructions, at most {MAX_CONTENT} characters."""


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


class CreateSkill(BaseToolParam):
    """Save a new personal skill."""


class UpdateSkill(BaseToolParam):
    """Correct a skill. A shared one gets a personal version."""


class SkillTool(ToolCard):
    """The skills of a team's user, and those shared with everyone.

    Attributes:
        scope_ids: The scope ids whose skills this agent sees.
        scope_metadata_keys: The team's metadata fields, from general to precise.
        max_skills: How many skills are listed at most, the most precise first.
        skills: The list the agent reads.
        use_skill: Open a skill, listed or not.
        create_skill: Save a new skill for the user.
        update_skill: Correct a skill of the user, or make their own version of a shared one.
        param: The card's own list. When it is not empty, the store and the fields above are
            not used. ``False`` switches the card off.
    """

    scope_ids: list[ScopeId] = []
    scope_metadata_keys: list[str] = []
    max_skills: int = Field(default=30, ge=1)

    skills: SkillMenu | bool = True
    use_skill: UseSkill | bool = True
    create_skill: CreateSkill | bool = False
    update_skill: UpdateSkill | bool = False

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
        """Return the tools that the card enables."""
        if own := self._own_list():
            exposed = TOOL_CALL in own.expose
            return [self._use_skill_factory(own, lambda n: _read_entry(own, n))] if exposed else []
        access = self._access
        if access is None:
            return []

        def read(name: str) -> str:
            return answer("use_skill", lambda: self._read(access, name), STORE_FAILED)

        tools: list[Callable[..., Any]] = []
        if use := _resolve(self.use_skill, UseSkill, TOOL_CALL):
            tools.append(self._use_skill_factory(use, read))
        if create := _resolve(self.create_skill, CreateSkill, TOOL_CALL):
            tools.append(self._create_skill_factory(access, create))
        if update := _resolve(self.update_skill, UpdateSkill, TOOL_CALL):
            tools.append(self._update_skill_factory(access, update))
        return tools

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

        use_skill.__doc__ = params.format_docstring(use_skill.__doc__)
        return use_skill

    def _create_skill_factory(
        self, access: LibraryAccess, params: CreateSkill
    ) -> Callable[..., Any]:
        def create_skill(name: str, description: str, content: str, applies_to: list[str]) -> str:
            return answer(
                "create_skill",
                lambda: self._create(access, name, description, content, applies_to),
                WRITE_FAILED,
            )

        def create_common_skill(name: str, description: str, content: str) -> str:
            return create_skill(name, description, content, [])

        tool: Callable[..., Any] = create_common_skill
        docstring = CREATE_DOCSTRING
        if access.condition_names:
            tool = create_skill
            docstring += f"\n    {access.applies_to_line('skill')}"
        tool.__name__ = "create_skill"
        tool.__doc__ = params.format_docstring(docstring)
        return tool

    def _update_skill_factory(
        self, access: LibraryAccess, params: UpdateSkill
    ) -> Callable[..., Any]:
        def update_skill(name: str, edits: list[SkillEdit], description: str | None = None) -> str:
            """Correct or complete one of your skills.

            Open the skill first. All the edits are saved, or none. A skill shared with everyone
            is not changed: your user gets their own version of it. The change applies wherever
            the skill does, so leave out what concerns one client only.

            Args:
                name: The skill's name, exactly as the list spells it.
                edits: Changes to the content, each applied to the result of the one before.
                    old_string is copied exactly from the skill and must be there only once,
                    unless replace_all is true. An empty list changes the description only.
                description: The new description. Leave it out to keep the current one.
            """

            def update() -> str:
                try:
                    return self._update(access, name, edits, description)
                except (RecordChangedError, NameTakenError):  # another agent or the user wrote it
                    return self._update(access, name, edits, description)

            return answer("update_skill", update, WRITE_FAILED)

        update_skill.__doc__ = params.format_docstring(update_skill.__doc__)
        return update_skill

    # --- What the store holds ---

    def _select(self, access: LibraryAccess) -> SkillsState:
        caller = access.caller
        return SkillsState.of(
            access.library.select_skills(caller.author.user_id, caller.match, limit=self.max_skills)
        )

    def _named(self, access: LibraryAccess, name: str) -> list[SkillSummary]:
        caller = access.caller
        return access.library.skills_named(caller.author.user_id, caller.match, name)

    def _open(self, access: LibraryAccess, name: str) -> SkillRecord:
        if found := self._named(access, name):
            return cast(SkillRecord, access.library.get(found[0].id, access.caller))
        names = ", ".join(skill.name for skill in self._select(access).skills)
        known = f"Your skills: {names}." if names else "You have none."
        raise RetriableError(f"No skill is named '{name}'. {known}")

    def _read(self, access: LibraryAccess, name: str) -> str:
        record = self._open(access, name)
        return f"{record.name}\n\n{record.content}"

    def _create(
        self,
        access: LibraryAccess,
        name: str,
        description: str,
        content: str,
        applies_to: list[str],
    ) -> str:
        name = name.strip()
        scope = access.scope(applies_to)
        where = describe_scope(scope)
        named = self._named(access, name)
        if any(skill.scope == scope for skill in named):
            # ``update_skill`` changes the first one only.
            advice = "Change that skill instead, or choose" if named[0].scope == scope else "Choose"
            raise RetriableError(
                f"A skill named '{name}' already applies to: {where}. {advice} another name."
            )
        author = access.caller.author
        skill = SkillRecord(
            owner=author.user_id,
            author=author,
            scope=scope,
            name=name,
            description=description,
            content=content,
        )
        created = access.library.create(skill, access.caller)

        done = f"Created '{name}'. It applies to: {where}."
        opened, *hidden = self._named(access, name)
        if opened.id != created.id:
            where = describe_scope(opened.scope)
            return f"{done} Here, use_skill still opens the one that applies to: {where}."
        if hidden:
            return f"{done} It hides the one that applies to: {describe_scope(hidden[0].scope)}."
        return done

    def _update(
        self, access: LibraryAccess, name: str, edits: list[SkillEdit], description: str | None
    ) -> str:
        current = self._open(access, name)
        changes = {"content": apply_edits(current.content, edits)}
        if description is not None:
            changes["description"] = description.strip()
        new = current.model_copy(update=changes)
        if new == current:
            return f"Nothing to change: '{name}' already reads like this."

        if current.owner == SHARED_SCOPE:
            own = new.model_copy(update={"owner": access.caller.author.user_id})
            access.library.create(own, access.caller)
            done = f"Saved your user's own version of the shared skill '{name}'."
        else:
            access.library.update(new, access.caller, expected_version=current.version)
            done = f"Updated '{name}'."
        done = f"{done} It applies to: {describe_scope(current.scope)}."
        changed = difference(current.content, new.content)
        return f"{done}\n{changed}" if changed else done
