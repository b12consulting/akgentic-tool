"""Team management tool implementation.

Provides hire, fire, and team awareness capabilities as a reusable ToolCard
that can be attached to any agent.
"""

import logging
import random
from collections.abc import Callable
from typing import Any, cast

from pydantic import ConfigDict, Field, PrivateAttr, field_validator

from akgentic.core.actor_address import ActorAddress
from akgentic.core.agent import Akgent
from akgentic.core.agent_card import AgentCard
from akgentic.core.agent_config import BaseConfig
from akgentic.core.orchestrator import Orchestrator
from akgentic.core.utils.serializer import SerializableBaseModel
from akgentic.tool.core import (
    COMMAND,
    LLM_CONTEXT,
    TOOL_CALL,
    BaseToolParam,
    Channels,
    ContextState,
    ToolCard,
    _resolve,
    normalize_system_prompt_to_llm_context,
)
from akgentic.tool.core.observer import ToolObserver
from akgentic.tool.errors import (
    MemberDescriptionRefusedError,
    MemberNameRefusedError,
    RetriableError,
    RoleNotHireableError,
)
from akgentic.tool.team.activity import (
    TEAM_ACTIVITY_ACTOR_NAME,
    TEAM_ACTIVITY_ACTOR_ROLE,
    ActivitySnapshot,
    GetTeamActivity,
    SummaryBudget,
    TeamActivityActor,
    TeamActivityReport,
    apply_summaries,
    apply_truncations,
    build_snapshot,
)
from akgentic.tool.team.observer import TeamManagementToolObserver
from akgentic.tool.team.state import (
    RoleCatalogState,
    RoleRow,
    TeamMemberRow,
    TeamRosterState,
)

logger = logging.getLogger(__name__)

MEMBER_DESCRIPTION_MAX_CHARS = 120
"""Longest member description a hire accepts, counted after strip and line-break folding."""


# MemberHire is filled in by the LLM through ``hire_members``. It refuses an
# undeclared key, so a misspelt ``nmae`` gets a retry instead of a silently
# auto-named member (issue #461). It is an argument, never persisted state.
class MemberHire(SerializableBaseModel):
    """One member to hire: a role, and optionally its name and what it is for."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., description="Role to hire; it must be marked hireable.")
    name: str | None = Field(
        default=None,
        description=(
            "Optional name everyone will address the member by, e.g. '@BrakingConnector'. "
            "'@' is added when missing; it must not start with '#', contain whitespace, "
            "or be taken already. Omit it for an auto-generated @<Role><Number>."
        ),
    )
    # No max_length here: the one length rule lives in the hire guard, which the
    # command path (not pydantic-validated) goes through too.
    description: str = Field(
        default="",
        description=(
            "What this member is for, shown to the whole team in the roster after its "
            "role, e.g. 'Braking system x Urban commute'. One line of at most "
            f"{MEMBER_DESCRIPTION_MAX_CHARS} characters; line breaks become spaces. "
            "It cannot be changed after the hire."
        ),
    )


class HireTeamMember(BaseToolParam):
    """Hire new team members by role, each optionally named."""

    expose: set[Channels] = {TOOL_CALL, COMMAND}


class FireTeamMember(BaseToolParam):
    """Fire existing team members by name."""

    expose: set[Channels] = {TOOL_CALL, COMMAND}


class GetTeamRoster(BaseToolParam):
    """Get current team roster as structured context state."""

    expose: set[Channels] = {LLM_CONTEXT, COMMAND}

    _normalize_expose = field_validator("expose", mode="after")(
        normalize_system_prompt_to_llm_context
    )


class GetRoleProfiles(BaseToolParam):
    """Get every role profile, marked hireable or not, as structured context state."""

    expose: set[Channels] = {LLM_CONTEXT, COMMAND}

    _normalize_expose = field_validator("expose", mode="after")(
        normalize_system_prompt_to_llm_context
    )


def _hireable_roles(agent_catalog: list[AgentCard]) -> list[str]:
    """The roles the catalog permits hiring, sorted.

    This is the only list any hire failure advertises, miss or refusal. It is
    derived from the catalog the caller already holds rather than from
    ``Orchestrator.get_available_roles()``, which returns the unfiltered key list
    and would therefore advertise roles a hire is bound to decline.

    Args:
        agent_catalog: The agent cards to filter.

    Returns:
        Sorted role names whose card carries ``can_be_hired``.
    """
    return sorted(card.role for card in agent_catalog if card.can_be_hired)


def _hire_error(
    hired_members: list[str],
    missing_roles: list[str],
    refused_roles: list[str],
    refused_names: list[tuple[MemberHire, str]],
    refused_descriptions: list[tuple[MemberHire, str]],
    hireable_roles: list[str],
) -> RetriableError:
    """Build the aggregate ``hire_members`` failure: its message and its type.

    A missing card, a refused role, a refused name and a refused description are
    four different failures and each gets its own sentence: telling the model a
    live colleague's card "cannot be found" would send it hunting for a role that
    is right there in the catalog, and a refused name or description says nothing
    about the role at all.

    The two role sentences advertise the same list. Every role failure can prompt
    only one action — another hire — so a list the model may not hire from would
    invite a refused retry, and the two failures would disagree about what it may
    do next. The roles it cannot hire are in its prompt, marked. The name and
    description sentences advertise no roles: the role was fine, the argument must
    change. A refused description is keyed by role, plus the name when one was given.

    The aggregate is a ``RoleNotHireableError`` only when every failure is a role
    refusal, so a caller can still tell those apart without parsing the message;
    any other mix is a plain ``RetriableError``.

    Args:
        hired_members: Entries hired before the failures, if any.
        missing_roles: Roles with no card in the catalog.
        refused_roles: Roles whose card forbids hiring.
        refused_names: Each member whose name was refused, with the broken rule.
        refused_descriptions: Each member whose description was refused, with the
            broken rule.
        hireable_roles: The hireable roles, for both role sentences.

    Returns:
        The error to raise, its message carrying the partial-success prefix when
        anything was hired.
    """
    parts: list[str] = []
    if hired_members:
        parts.append(f"Partial success - Members hired: {hired_members}.")
    if missing_roles:
        details = "; ".join([f"role '{role}'" for role in missing_roles])
        parts.append(
            f"Hire errors - cannot find agent card(s) for {details}. "
            f"Hireable roles: {hireable_roles}"
        )
    if refused_roles:
        details = "; ".join([f"role '{role}'" for role in refused_roles])
        parts.append(f"Hire errors - {details} cannot be hired. Hireable roles: {hireable_roles}")
    if refused_names:
        details = "; ".join(
            f"'{member.name}' (role '{member.role}'): {rule}" for member, rule in refused_names
        )
        parts.append(f"Hire errors - member name(s) refused: {details}.")
    if refused_descriptions:
        details = "; ".join(
            f"role '{member.role}'"
            + ("" if member.name is None else f" (name '{member.name}')")
            + f": {rule}"
            for member, rule in refused_descriptions
        )
        parts.append(f"Hire errors - member description(s) refused: {details}.")
    message = " ".join(parts)
    if refused_roles and not (missing_roles or refused_names or refused_descriptions):
        return RoleNotHireableError(message)
    return RetriableError(message)


def _validated_member_name(name: str) -> str:
    """Apply the member-name rules to an explicitly requested name (ADR-061 Decision 6).

    In order: strip; refuse an empty name (a bare ``@`` included); refuse a
    ``#`` prefix, which marks tool actors the roster and recipients exclude;
    refuse whitespace, since an ``@name`` is matched whole; prefix ``@`` when
    missing, since a recipient without it is read as a role to hire. Uniqueness
    is not checked here — the orchestrator's reservation is the only check.

    Args:
        name: The requested name. Typed ``str``, but the command path is not
            pydantic-validated, so the type is checked too.

    Returns:
        The name to reserve, ``@``-prefixed.

    Raises:
        MemberNameRefusedError: The name breaks a rule; the message names it.
    """
    if not isinstance(name, str):
        raise MemberNameRefusedError("member name must be a string")
    stripped = name.strip()
    if stripped in ("", "@"):
        raise MemberNameRefusedError("member name cannot be empty")
    if stripped.startswith("#"):
        raise MemberNameRefusedError(
            f"member name '{stripped}' cannot start with '#', the prefix of tool actors"
        )
    if any(char.isspace() for char in stripped):
        raise MemberNameRefusedError(f"member name '{stripped}' cannot contain whitespace")
    return stripped if stripped.startswith("@") else f"@{stripped}"


def _validated_member_description(description: str) -> str:
    """Apply the member-description rules to a hire's description (ADR-061 Decision 3).

    In order: refuse a non-string; strip; fold every line break to one space,
    since the roster is line-based (``str.splitlines()`` boundaries, so ``\\r\\n``
    is one break; no other whitespace is collapsed); refuse a result longer than
    ``MEMBER_DESCRIPTION_MAX_CHARS``. Empty is allowed: the member is undescribed.

    Args:
        description: The requested description. Typed ``str``, but the command
            path is not pydantic-validated, so the type is checked too.

    Returns:
        The description to store on the member's config.

    Raises:
        MemberDescriptionRefusedError: The description breaks a rule; the message
            names it, with the limit and the actual length for a long one.
    """
    if not isinstance(description, str):
        raise MemberDescriptionRefusedError("member description must be a string")
    folded = " ".join(description.strip().splitlines())
    if len(folded) > MEMBER_DESCRIPTION_MAX_CHARS:
        raise MemberDescriptionRefusedError(
            f"member description is {len(folded)} characters; "
            f"the limit is {MEMBER_DESCRIPTION_MAX_CHARS}"
        )
    return folded


def _reserve_member_name(orchestrator_proxy: Orchestrator, role: str, requested: str | None) -> str:
    """Reserve the requested name, or the first free generated one, with the orchestrator.

    The reservation is atomic in the orchestrator (ADR-061 Decision 7), so two
    concurrent hires can never both hold one name. A refused reservation is
    never released: release does not check ownership and would free someone
    else's reservation.

    Args:
        orchestrator_proxy: Proxy to the orchestrator actor.
        role: Role being hired, for the generated ``@<Role><100-999>`` name.
        requested: The validated explicit name, or ``None`` to generate one.

    Returns:
        The reserved name. The caller releases it once ``createActor`` is done.

    Raises:
        MemberNameRefusedError: The requested name is taken.
    """
    if requested is not None:
        if not orchestrator_proxy.reserve_member_name(requested):
            raise MemberNameRefusedError(f"member name '{requested}' is already taken")
        return requested
    role_prefix = f"@{role.replace(' ', '')}"
    suffix = random.randint(100, 999)
    while not orchestrator_proxy.reserve_member_name(f"{role_prefix}{suffix}"):
        suffix += 1
    return f"{role_prefix}{suffix}"


def _hire_single_member(
    orchestrator_proxy: Orchestrator,
    observer: TeamManagementToolObserver,
    role: str,
    name: str | None,
    description: str = "",
    agent_catalog: list[AgentCard] | None = None,
) -> ActorAddress:
    """Core hire logic for a single member: the one guard both call paths share.

    Args:
        orchestrator_proxy: Proxy to the orchestrator actor.
        observer: TeamManagementToolObserver for actor creation and hooks.
        role: Role to hire.
        name: Optional specific name. If None, auto-generated.
        description: What the member is for. Validated, then written to the
            member's ``config.description`` — always, empty included, so a card's
            own ``config.description`` never reaches a hired instance.
        agent_catalog: Pre-fetched catalog. If None, fetched from orchestrator.

    Returns:
        ActorAddress: Address of the newly hired child actor.

    Raises:
        RetriableError: If no agent card found for the role.
        RoleNotHireableError: If the card exists but its ``can_be_hired`` is
            ``False`` — the team does not permit hiring that role.
        MemberNameRefusedError: If the requested name breaks a naming rule or
            the orchestrator refuses to reserve it (taken).
        MemberDescriptionRefusedError: If the description is not a string or is
            longer than ``MEMBER_DESCRIPTION_MAX_CHARS`` once folded. Checked
            before the name is reserved, so a refusal reserves and creates nothing.
        ValueError: If agent class is a string (configuration error).
    """
    if agent_catalog is None:
        agent_catalog = orchestrator_proxy.get_agent_catalog()
    agent_card = next((card for card in agent_catalog if card.role == role), None)
    if agent_card is None:
        raise RetriableError(
            f"Hire error - cannot find agent card for role '{role}'. "
            f"Hireable roles: {_hireable_roles(agent_catalog)}"
        )

    # The single hire guard. Both call paths funnel through here, so one check
    # covers them both — and it sits above createActor, so a refused role costs
    # no actor. The flag defaults to False, making the guard fail-closed: a card
    # nobody marked hireable is refused.
    if not agent_card.can_be_hired:
        raise RoleNotHireableError(
            f"Hire error - role '{role}' cannot be hired. "
            f"Hireable roles: {_hireable_roles(agent_catalog)}"
        )

    actor_class = agent_card.get_agent_class()
    if isinstance(actor_class, str):
        raise ValueError(f"Hire error - agent class for role {role} is a string, not a type.")

    requested = None if name is None else _validated_member_name(name)
    member_description = _validated_member_description(description)
    agent_card_config = agent_card.get_config_copy()
    agent_card_config.role = role
    agent_card_config.description = member_description

    child_name = _reserve_member_name(orchestrator_proxy, role, requested)
    # Release only after createActor: the member's StartMessage is already in the
    # orchestrator's inbox by then, ahead of the release, so the name is never free.
    try:
        agent_card_config.name = child_name
        child_address = observer.createActor(actor_class, config=agent_card_config)
    finally:
        orchestrator_proxy.release_member_name(child_name)
    observer.on_hire(child_address)

    logger.info(f"Hired {role} agent: {child_name} at {child_address}")
    return child_address


def _fire_single_member(
    orchestrator_proxy: Orchestrator,
    observer: TeamManagementToolObserver,
    name: str,
) -> str:
    """Core fire logic for a single member.

    Args:
        orchestrator_proxy: Proxy to the orchestrator actor.
        observer: TeamManagementToolObserver for hooks.
        name: Name of the member to fire.

    Returns:
        The fired member's name.

    Raises:
        RetriableError: If member not found in team.
    """
    address = orchestrator_proxy.get_team_member(name)
    if address is None:
        team_members = [member.name for member in orchestrator_proxy.get_team()]
        raise RetriableError(
            f"Fire error - member '{name}' not part of the team. "
            f"Current team members: {team_members}"
        )

    observer.proxy_ask(address, Akgent).stop()
    observer.on_fire(address)
    logger.info(f"Fired team member: {name}")
    return name


def _build_roster_state(orchestrator_proxy: Orchestrator, self_name: str) -> TeamRosterState:
    """Snapshot the team roster, shaped for one agent (ADR-037 §5).

    Per-agent shaping happens here, at production time: ``#``-prefixed tool
    actors never enter the rows, and ``is_self`` is baked in so the renderers
    take no agent argument.

    Each row's description comes from ``get_member_descriptions()`` joined on
    ``agent_id`` — never from the address, which carries none (ADR-061 Decision 2).
    The team is read first: ``render_delta`` announces a member once, so a member
    must never appear before its description does. Every member in the team list
    had started before the second call, and a description never changes, so the
    second call has it. A member started between the two calls is in the
    descriptions only; the join ignores it and the next build lists it, described.

    Args:
        orchestrator_proxy: Proxy to the orchestrator actor.
        self_name: The observing agent's own actor name.

    Returns:
        The roster state; empty ``members`` when the team is empty.
    """
    team = orchestrator_proxy.get_team()
    descriptions = orchestrator_proxy.get_member_descriptions()
    members = [
        TeamMemberRow(
            name=member.name,
            role=member.role,
            is_self=member.name == self_name,
            description=descriptions.get(member.agent_id, ""),
        )
        for member in team
        if not member.name.startswith("#")  # Exclude tool actors
    ]
    return TeamRosterState(members=members)


def _build_role_catalog_state(orchestrator_proxy: Orchestrator) -> RoleCatalogState:
    """Snapshot the whole role catalog, each row carrying its hireability (ADR-037 §5).

    ``can_be_hired`` is read straight off the card. A defaulted ``getattr`` shim
    would render an entire team non-hireable against a core older than the
    declared floor instead of failing where the mismatch is.

    Args:
        orchestrator_proxy: Proxy to the orchestrator actor.

    Returns:
        The catalog state; empty ``roles`` when the catalog is empty.
    """
    roles = [
        RoleRow(
            role=card.role,
            description=card.description,
            skills=list(card.skills),
            can_be_hired=card.can_be_hired,
        )
        for card in orchestrator_proxy.get_agent_catalog()
    ]
    return RoleCatalogState(roles=roles)


class TeamTool(ToolCard):
    """Team management tool for hiring, firing, and team awareness.

    Provides:
    - hire_members(members: list[MemberHire]) -> str: Hire team members, optionally named
    - fire_members(names: list[str]) -> str: Fire team members
    - team_activity() -> TeamActivityReport: Who is mid-handler (opt-in, no summarizer)
    - Team roster context state: Current team composition, delivered as deltas
    - Role catalog context state: Every role and description, each marked hireable
      or not, delivered as deltas
    """

    hire_team_members: HireTeamMember | bool = Field(
        default=True, description="Enable hiring team members (default: True)"
    )
    fire_team_members: FireTeamMember | bool = Field(
        default=True, description="Enable firing team members (default: True)"
    )
    get_role_profiles: GetRoleProfiles | bool = Field(
        default=True,
        description="Expose the role catalog as structured context state (default: True)",
    )
    get_team_roster: GetTeamRoster | bool = Field(
        default=True,
        description="Expose the team roster as structured context state (default: True)",
    )
    get_team_activity: GetTeamActivity | bool = Field(
        default=False,
        description="Enable the team_activity report (default: False, opt-in)",
    )

    # Runtime handle: an actor proxy is not serializable and never a field.
    _activity_proxy: TeamActivityActor | None = PrivateAttr(default=None)

    def observer(self, observer: ToolObserver) -> "TeamTool":
        """Attach observer and set up the orchestrator proxy.

        Requires a TeamManagementToolObserver for actor system access. The
        parameter keeps the base ``ToolObserver`` type — ``ToolFactory`` attaches
        one observer to every card uniformly, so narrowing it would break
        substitutability; :meth:`_team_observer` applies the narrower type.

        Args:
            observer: Observer implementing TeamManagementToolObserver protocol

        Returns:
            Self, enabling method chaining

        Raises:
            ValueError: If observer.orchestrator is None
        """
        super().observer(observer)  # store the observer weakly via the base setter
        team_observer = self._team_observer()
        if team_observer.orchestrator is None:
            raise ValueError("TeamTool requires access to the orchestrator.")

        self._orchestrator_proxy = team_observer.proxy_ask(
            team_observer.orchestrator, Orchestrator
        )
        self._bind_activity_actor(team_observer)
        return self

    def _bind_activity_actor(self, observer: TeamManagementToolObserver) -> None:
        """Bind the ``#TeamActivity`` singleton — only when a summarizer is configured.

        Two independent gates, and conflating them is the defect this shape exists
        to prevent. ``get_team_activity`` alone exposes ``team_activity`` as pure
        telemetry plus truncation; the actor exists *solely* to cache summaries, so
        with no summarizer there is nothing to cache and the team pays for no actor
        at all — which is what makes a default-on capability safe on the most
        widely used card in the package.

        The cache actor is reached through an **ask** proxy and its TELL-shaped
        ``request`` is called on that same proxy. That is safe rather than a partial
        adoption of the mechanism: ``request`` adds to a set, spawns a worker and
        tells it the payload — all O(1) on the cache actor's thread, so the ask
        never waits on external work.

        Args:
            observer: The team observer, already validated by :meth:`observer`.
        """
        gta = _resolve(self.get_team_activity, GetTeamActivity)
        if gta is None or gta.summarizer is None:
            return

        activity_addr = self._orchestrator_proxy.getChildrenOrCreate(
            TeamActivityActor,
            config=BaseConfig(
                name=TEAM_ACTIVITY_ACTOR_NAME,
                role=TEAM_ACTIVITY_ACTOR_ROLE,
            ),
        )
        self._activity_proxy = observer.proxy_ask(activity_addr, TeamActivityActor)

    def _team_observer(self) -> TeamManagementToolObserver:
        """Live observer typed as the team protocol. Raises once the agent stops.

        Conformance is a documented precondition of :meth:`observer`, not a runtime
        gate — observers are duck-typed, so a non-conforming one fails at first use
        just as it did before.
        """
        return cast(TeamManagementToolObserver, self._observer)

    def _team_observer_or_none(self) -> TeamManagementToolObserver | None:
        """Live observer typed as the team protocol; ``None`` once the agent stops."""
        return cast(TeamManagementToolObserver | None, self._observer_or_none())

    def get_context_states(self) -> list[Callable[[], ContextState | None]]:
        """Get context-state providers for team context (ADR-037 §5).

        Returns:
            List of zero-arg providers (roster and/or role catalog).
        """
        providers: list[Callable[[], ContextState | None]] = []

        if gtr := _resolve(self.get_team_roster, GetTeamRoster, LLM_CONTEXT):
            providers.append(self._team_roster_state_factory(gtr))

        if grp := _resolve(self.get_role_profiles, GetRoleProfiles, LLM_CONTEXT):
            providers.append(self._role_catalog_state_factory(grp))

        return providers

    def get_tools(self) -> list[Callable[..., Any]]:
        """Get LLM-callable tools for team management.

        Returns:
            List of callable tools (hire_members and/or fire_members)
        """
        tools: list[Callable[..., Any]] = []

        if htm := _resolve(self.hire_team_members, HireTeamMember, TOOL_CALL):
            tools.append(self._hire_members_factory(htm))

        if ftm := _resolve(self.fire_team_members, FireTeamMember, TOOL_CALL):
            tools.append(self._fire_members_factory(ftm))

        if gta := _resolve(self.get_team_activity, GetTeamActivity, TOOL_CALL):
            tools.append(self._team_activity(gta))

        return tools

    def get_commands(self) -> dict[type[BaseToolParam], Callable[..., Any]]:
        """Get programmatic commands for inter-agent orchestration.

        Returns:
            Dict mapping param class to callable.
        """
        commands: dict[type[BaseToolParam], Callable[..., Any]] = {}

        if htm := _resolve(self.hire_team_members, HireTeamMember, COMMAND):
            commands[HireTeamMember] = self._hire_member_command_factory(htm)

        if ftm := _resolve(self.fire_team_members, FireTeamMember, COMMAND):
            commands[FireTeamMember] = self._fire_member_command_factory(ftm)

        if gtr := _resolve(self.get_team_roster, GetTeamRoster, COMMAND):
            commands[GetTeamRoster] = self._team_roster_command_factory(gtr)

        if grp := _resolve(self.get_role_profiles, GetRoleProfiles, COMMAND):
            commands[GetRoleProfiles] = self._role_profiles_command_factory(grp)

        if gta := _resolve(self.get_team_activity, GetTeamActivity, COMMAND):
            commands[GetTeamActivity] = self._team_activity(gta)

        return commands

    def _hire_members_factory(self, params: HireTeamMember) -> Callable[..., Any]:
        """Create hire_members tool callable.

        Args:
            params: Configuration for hire capability

        Returns:
            Callable that hires team members
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def hire_members(members: list[MemberHire]) -> str:
            """Hire new team members, each with a role, optionally a name and a description.

            Creates one agent actor per member. Only roles the team marks hireable
            can be hired; the role list states which those are. Give a member a
            name when you hire one role several times for different jobs, so that
            everyone can tell them apart (e.g. '@BrakingConnector'); without a name
            it is auto-generated as @<Role><RandomNumber>. Give it a description
            saying what it is for (e.g. 'Braking system x Urban commute'): every
            member reads it in the team roster, after the member's role.

            Name rules: surrounding spaces are stripped and '@' is added when
            missing; a name must not be empty, start with '#' or contain
            whitespace, and must not be taken by a member or by another hire in
            progress. A refused name is reported per member; fix the name and
            hire that member again.

            Description rules: surrounding spaces are stripped and every line
            break becomes one space; the result must be at most 120 characters.
            Empty is allowed. A description cannot be changed after the hire. A
            refused description is reported per member; shorten it and hire that
            member again.

            Note: Should only be used when explicitly requested by user to prevent
            unnecessary agent proliferation. Do not contact him just to greet.

            Args:
                members: Members to hire, each a role (marked hireable), an
                    optional name and an optional description.

            Returns:
                Confirmation message with hired member names, each described
                member followed by its description in parentheses
                (e.g., 'Members hired: [@BrakingConnector (Braking system), @Tester456]')
            """
            observer = observer_or_none()
            if observer is None:
                raise RetriableError("Team is shutting down; cannot hire.")
            if not members:
                raise RetriableError("No members provided. Specify at least one member to hire.")

            hired_members: list[str] = []
            missing_roles: list[str] = []
            refused_roles: list[str] = []
            refused_names: list[tuple[MemberHire, str]] = []
            refused_descriptions: list[tuple[MemberHire, str]] = []
            agent_catalog = orchestrator_proxy.get_agent_catalog()

            for member in members:
                try:
                    child_address = _hire_single_member(
                        orchestrator_proxy,
                        observer,
                        member.role,
                        member.name,
                        member.description,
                        agent_catalog=agent_catalog,
                    )
                    # The guard accepted it, so this re-applies the one rule, not a copy.
                    description = _validated_member_description(member.description)
                    hired_members.append(
                        f"{child_address.name} ({description})"
                        if description
                        else child_address.name
                    )
                # Subclass clauses must precede the base one, or they are unreachable.
                except RoleNotHireableError:
                    refused_roles.append(member.role)
                except MemberNameRefusedError as error:
                    refused_names.append((member, error.rule))
                except MemberDescriptionRefusedError as error:
                    refused_descriptions.append((member, error.rule))
                except RetriableError:
                    missing_roles.append(member.role)

            if not (missing_roles or refused_roles or refused_names or refused_descriptions):
                return f"Members hired: {hired_members}"

            raise _hire_error(
                hired_members,
                missing_roles,
                refused_roles,
                refused_names,
                refused_descriptions,
                _hireable_roles(agent_catalog),
            )

        hire_members.__doc__ = params.format_docstring(hire_members.__doc__)
        return hire_members

    def _hire_member_command_factory(self, params: HireTeamMember) -> Callable[..., Any]:
        """Create hire_member command callable.

        Args:
            params: Configuration for hire capability

        Returns:
            Callable that hires a single team member
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def hire_member(role: str, name: str | None = None, description: str = "") -> ActorAddress:
            """Hire a single new team member with the given role.

            Creates a new agent actor with the specified role. If no name is
            provided, one is auto-generated as @<Role><RandomNumber>. A given
            name is stripped and '@'-prefixed when missing; it is refused when
            empty, starting with '#', containing whitespace, or already taken.
            A given description is stripped and its line breaks folded to one
            space each; it is refused when not a string or longer than 120
            characters. It is shown in every member's roster and cannot be
            changed after the hire.

            Args:
                role: Role to hire (must be marked hireable)
                name: Optional name for the member; '@' is added when missing
                description: Optional one-line description of what the member is for

            Returns:
                Address of the newly hired member.
            """
            observer = observer_or_none()
            if observer is None:
                raise RetriableError("Team is shutting down; cannot hire.")
            return _hire_single_member(orchestrator_proxy, observer, role, name, description)

        return hire_member

    def _fire_members_factory(self, params: FireTeamMember) -> Callable[..., Any]:
        """Create fire_members tool callable.

        Args:
            params: Configuration for fire capability

        Returns:
            Callable that fires team members
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def fire_members(names: list[str]) -> str:
            """Fire multiple team members with the given names.

            Stops member actors and removes them from team. Member names typically
            start with '@' (e.g., '@Developer123').

            Note: Should only be used when explicitly requested by user to prevent
            accidental team disruption.

            Args:
                names: List of member names to fire (e.g., ['@Developer123', '@Tester456'])

            Returns:
                Combined confirmation messages (e.g., "Members fired: @Developer123, @Tester456")
            """
            observer = observer_or_none()
            if observer is None:
                raise RetriableError("Team is shutting down; cannot fire.")
            if not names:
                raise RetriableError("No names provided. Specify at least one member name to fire.")

            fired_members = []
            errors = []
            for name in names:
                try:
                    _fire_single_member(orchestrator_proxy, observer, name)
                    fired_members.append(name)
                except RetriableError:
                    errors.append(name)
                    logger.error(f"Fire error, team member not part of the team: {name}")

            if errors:
                team_members = [member.name for member in orchestrator_proxy.get_team()]
                error_details = "; ".join([f"member '{e}'" for e in errors])
                error_message = f"Fire errors - {error_details} not part of the team. "
                error_message += f"Current team members: {team_members}"
                if fired_members:
                    error_message = (
                        f"Partial success - Members fired: {fired_members}. " + error_message
                    )
                raise RetriableError(error_message)

            return f"Members fired: {', '.join(fired_members)}"

        fire_members.__doc__ = params.format_docstring(fire_members.__doc__)
        return fire_members

    def _fire_member_command_factory(self, params: FireTeamMember) -> Callable[..., Any]:
        """Create fire_member command callable.

        Args:
            params: Configuration for fire capability

        Returns:
            Callable that fires a single team member
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def fire_member(name: str) -> str:
            """Fire a team member with the given name.

            Stops the member actor and removes them from the team.

            Args:
                name: Member name to fire (e.g., '@Developer123')

            Returns:
                Confirmation message (e.g., "Member @Developer123 has been fired.")
            """
            observer = observer_or_none()
            if observer is None:
                raise RetriableError("Team is shutting down; cannot fire.")
            _fire_single_member(orchestrator_proxy, observer, name)
            return f"Member {name} has been fired."

        return fire_member

    def _team_roster_state_factory(
        self, params: GetTeamRoster
    ) -> Callable[[], ContextState | None]:
        """Create the roster context-state provider.

        Args:
            params: Configuration for the roster capability

        Returns:
            Zero-arg provider producing a roster snapshot, or ``None`` when the
            state is unavailable. Never raises.
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def team_roster_state() -> TeamRosterState | None:
            try:
                observer = observer_or_none()
                if observer is None:
                    return None  # agent gone -> state unavailable
                return _build_roster_state(orchestrator_proxy, observer.myAddress.name)
            except Exception:
                logger.error("Failed to get team roster state", exc_info=True)
                return None

        return team_roster_state

    def _role_catalog_state_factory(
        self, params: GetRoleProfiles
    ) -> Callable[[], ContextState | None]:
        """Create the role-catalog context-state provider.

        Args:
            params: Configuration for the role-profiles capability

        Returns:
            Zero-arg provider producing a catalog snapshot, or ``None`` when the
            state is unavailable. Never raises.
        """
        orchestrator_proxy = self._orchestrator_proxy

        def role_catalog_state() -> RoleCatalogState | None:
            try:
                return _build_role_catalog_state(orchestrator_proxy)
            except Exception:
                logger.error("Failed to get role catalog state", exc_info=True)
                return None

        return role_catalog_state

    def _team_roster_command_factory(self, params: GetTeamRoster) -> Callable[..., Any]:
        """Create the team roster command callable.

        Args:
            params: Configuration for the roster capability

        Returns:
            Callable that renders the team roster
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent

        def team_members() -> str:
            """Get current team composition as context.

            Returns formatted list of team members with their roles, marking the
            current agent with '[you]'. Excludes tool actors (names starting with '#').

            Returns:
                Formatted team roster or empty string if no members
            """
            try:
                observer = observer_or_none()
                if observer is None:
                    return ""  # agent gone -> no roster context
                return _build_roster_state(
                    orchestrator_proxy, observer.myAddress.name
                ).render_full()
            except Exception:
                logger.error("Failed to get team roster", exc_info=True)
                return "Cannot get team roster..."

        return team_members

    def _role_profiles_command_factory(self, params: GetRoleProfiles) -> Callable[..., Any]:
        """Create the role profiles command callable.

        Args:
            params: Configuration for the role-profiles capability

        Returns:
            Callable that renders the role profiles
        """
        orchestrator_proxy = self._orchestrator_proxy

        def team_roles() -> str:
            """Get every team role, its description, and whether it can be hired.

            Returns a formatted list of the roles in the agent catalog, each with
            its description, its skills, and a ``[hireable]`` / ``[not hireable]``
            marker. When no role is hireable, the list closes with a line saying so.

            Returns:
                Formatted role profiles or empty string if no roles
            """
            try:
                return _build_role_catalog_state(orchestrator_proxy).render_full()
            except Exception:
                logger.error("Failed to get role profiles", exc_info=True)
                return "Cannot get role profiles..."

        return team_roles

    def _team_activity(self, params: GetTeamActivity) -> Callable[..., Any]:
        """Build the ``team_activity`` variant this configuration calls for.

        The signature follows the configuration rather than being fixed: without a
        summarizer the callable takes no ``summarize_over`` parameter at all, so
        the model cannot request a summary that nothing could produce. Two factories
        rather than two branches inside one, because two inner ``def``s of the same
        name in one function body is a redefinition mypy rejects.
        """
        if params.summarizer is not None:
            return self._team_activity_summarizing_factory(params)
        return self._team_activity_factory(params)

    def _activity_collector(self, params: GetTeamActivity) -> Callable[[], ActivitySnapshot]:
        """Bind the telemetry derivation shared by both ``team_activity`` variants.

        Args:
            params: Configuration for the team-activity capability.

        Returns:
            A zero-argument callable producing one snapshot per invocation.
        """
        orchestrator_proxy = self._orchestrator_proxy
        observer_or_none = self._team_observer_or_none  # bound method -> weak edge to agent
        stale_after_seconds = params.stale_after_seconds

        def collect() -> ActivitySnapshot:
            observer = observer_or_none()
            if observer is None:
                raise RetriableError("Team is shutting down; cannot report team activity.")
            return build_snapshot(
                orchestrator_proxy, observer.myAddress.agent_id, stale_after_seconds
            )

        return collect

    def _team_activity_factory(self, params: GetTeamActivity) -> Callable[..., Any]:
        """Create the truncate-only ``team_activity``: no cache proxy in scope.

        Args:
            params: Configuration for the team-activity capability.

        Returns:
            Callable reporting who is mid-handler, at no cost.
        """
        collect = self._activity_collector(params)
        max_task_chars = params.max_task_chars

        def team_activity() -> TeamActivityReport:
            """Report which teammates are currently handling a message, and on what.

            Derived from the team's own telemetry, so it costs nothing at all. Task
            text longer than the report budget is truncated.

            Returns:
                A ``TeamActivityReport``. Members that are idle, are you, are tool
                actors, or are the user proxy never appear.
            """
            snapshot = collect()
            return TeamActivityReport(
                generated_at=snapshot.generated_at,
                members=apply_truncations(snapshot.rows, snapshot.texts, max_task_chars),
                pending_summaries=0,
            )

        team_activity.__doc__ = params.format_docstring(team_activity.__doc__)
        return team_activity

    def _team_activity_summarizing_factory(self, params: GetTeamActivity) -> Callable[..., Any]:
        """Create the summarizing ``team_activity``: the threshold is the consent.

        Args:
            params: Configuration for the team-activity capability, with a
                summarizer set.

        Returns:
            Callable reporting who is mid-handler, summarizing on request.
        """
        activity_proxy = self._require_activity_proxy()
        collect = self._activity_collector(params)
        budget = SummaryBudget.from_params(params)

        def team_activity(summarize_over: int | None = None) -> TeamActivityReport:
            """Report which teammates are currently handling a message, and on what.

            Derived from team telemetry, so it costs no model call by default: task
            text longer than the report budget is simply truncated.

            Args:
                summarize_over: Omit (the default) for zero-cost truncation. Pass a
                    character count to summarize only tasks longer than it; the
                    summary is cached per task, so asking again is free. A summary
                    that has not arrived in time comes back truncated and is counted
                    in ``pending_summaries``.

            Returns:
                A ``TeamActivityReport``. Members that are idle, are you, are tool
                actors, or are the user proxy never appear.
            """
            snapshot = collect()
            members, pending_summaries = apply_summaries(
                snapshot.rows, snapshot.texts, activity_proxy, budget, summarize_over
            )
            return TeamActivityReport(
                generated_at=snapshot.generated_at,
                members=members,
                pending_summaries=pending_summaries,
            )

        team_activity.__doc__ = params.format_docstring(team_activity.__doc__)
        return team_activity

    def _require_activity_proxy(self) -> TeamActivityActor:
        """Return the bound cache proxy, or fail loudly if :meth:`observer` never ran."""
        if self._activity_proxy is None:
            raise ValueError(
                "TeamTool.observer() must run before the summarizing team_activity is built."
            )
        return self._activity_proxy
