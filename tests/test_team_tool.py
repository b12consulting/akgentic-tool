"""Unit tests for TeamTool."""

from __future__ import annotations

import re
import uuid
from unittest.mock import Mock

import pytest
from akgentic.core import ActorAddressProxy
from akgentic.core.actor_address import ActorAddress
from akgentic.core.agent import Akgent
from akgentic.core.agent_card import AgentCard
from akgentic.core.agent_config import BaseConfig
from akgentic.core.orchestrator import Orchestrator
from pydantic import ValidationError
from pydantic_ai import Tool

from akgentic.tool.core import TOOL_CALL
from akgentic.tool.errors import (
    MemberDescriptionRefusedError,
    MemberNameRefusedError,
    RetriableError,
    RoleNotHireableError,
)
from akgentic.tool.team import (
    FireTeamMember,
    GetRoleProfiles,
    GetTeamActivity,
    GetTeamRoster,
    HireTeamMember,
    MemberHire,
    TeamMemberRow,
    TeamRosterState,
    TeamTool,
)
from akgentic.tool.team.observer import TeamManagementToolObserver


def create_test_address(name: str, role: str = "Agent") -> ActorAddressProxy:
    """Create a mock ActorAddress for testing."""
    return ActorAddressProxy(
        {
            "__actor_address__": True,
            "__actor_type__": "test.Agent",
            "agent_id": str(uuid.uuid4()),
            "name": name,
            "role": role,
            "team_id": str(uuid.uuid4()),
            "squad_id": str(uuid.uuid4()),
            "is_user_proxy": False,
        }
    )


def _orchestrator_mock() -> Mock:
    """An orchestrator fake whose name reservation is explicit, never a truthy ``Mock``.

    ``Mock(spec=Orchestrator)`` answers ``reserve_member_name`` with a ``Mock``, which
    is truthy, so every hire would pass without exercising the reservation at all.
    ``get_member_descriptions`` is explicit for the same reason: the roster joins it,
    and a ``Mock`` would fail the row's ``str`` field inside a provider that swallows it.
    """
    orchestrator_mock = Mock(spec=Orchestrator)
    orchestrator_mock.reserve_member_name.return_value = True
    orchestrator_mock.release_member_name.return_value = None
    orchestrator_mock.get_member_descriptions.return_value = {}
    return orchestrator_mock


def mock_observer() -> Mock:
    """Create a mock TeamManagementToolObserver."""
    observer = Mock(spec=TeamManagementToolObserver)
    observer.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer.myAddress = create_test_address("@Manager", "Manager")

    # Mock orchestrator proxy
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team.return_value = []
    observer.proxy_ask.return_value = orchestrator_mock

    return observer


def test_team_tool_observer_attachment():
    """TeamTool.observer() sets up orchestrator proxy."""
    observer = mock_observer()

    tool = TeamTool()
    result = tool.observer(observer)

    assert result is tool  # Method chaining
    assert tool._observer is observer
    observer.proxy_ask.assert_called_once_with(observer.orchestrator, Orchestrator)


def test_team_tool_observer_requires_orchestrator():
    """TeamTool.observer() raises ValueError if no orchestrator."""
    observer = Mock(spec=TeamManagementToolObserver)
    observer.orchestrator = None

    tool = TeamTool()
    with pytest.raises(ValueError, match="requires access to the orchestrator"):
        tool.observer(observer)


def test_team_tool_get_tools_default():
    """TeamTool.get_tools() returns hire + fire by default; team_activity is opt-in."""
    tool = TeamTool()
    tool.observer(mock_observer())

    tools = tool.get_tools()
    assert len(tools) == 2
    assert tools[0].__name__ == "hire_members"
    assert tools[1].__name__ == "fire_members"


def test_team_tool_get_tools_with_team_activity_enabled():
    """Opting in adds team_activity to the dispatch surface."""
    tool = TeamTool(get_team_activity=True)
    tool.observer(mock_observer())

    tools = tool.get_tools()
    assert [callable_.__name__ for callable_ in tools] == [
        "hire_members",
        "fire_members",
        "team_activity",
    ]


def test_team_tool_get_tools_disabled():
    """TeamTool.get_tools() excludes disabled capabilities."""
    tool = TeamTool(
        hire_team_members=False, fire_team_members=False, get_team_activity=False
    )
    tool.observer(mock_observer())

    tools = tool.get_tools()
    assert len(tools) == 0


def test_team_tool_get_tools_partial():
    """TeamTool.get_tools() includes only enabled capabilities."""
    tool = TeamTool(
        hire_team_members=True, fire_team_members=False, get_team_activity=False
    )
    tool.observer(mock_observer())

    tools = tool.get_tools()
    assert len(tools) == 1
    assert tools[0].__name__ == "hire_members"


def test_hire_members_tool_execution():
    """hire_members validates role, creates actor, calls on_hire hook."""
    # Mock AgentCard with agent_class
    agent_card = Mock(spec=AgentCard)
    agent_card.role = "Developer"
    agent_card.agent_class = Mock  # Dynamic agent class (type)
    agent_card.can_be_hired = True  # the hire guard reads this (Story 30.1)

    config_mock = Mock(spec=BaseConfig)
    agent_card.get_config_copy.return_value = config_mock

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = [agent_card]
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.proxy_ask.return_value = orchestrator_mock
    observer_mock.createActor.return_value = create_test_address("@Developer123", "Developer")

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    result = hire_members([MemberHire(role="Developer")])

    assert isinstance(result, str)
    assert "Members hired:" in result
    assert "@Developer" in result
    observer_mock.createActor.assert_called_once()  # Agent primitive called
    observer_mock.on_hire.assert_called_once()  # Hook called


def test_hire_members_empty_list():
    """hire_members raises RetriableError for an empty members list, worded for members."""
    observer = mock_observer()
    tool = TeamTool()
    tool.observer(observer)
    hire_members = tool.get_tools()[0]

    with pytest.raises(
        RetriableError, match=r"^No members provided\. Specify at least one member to hire\.$"
    ):
        hire_members([])
    observer.proxy_ask.return_value.reserve_member_name.assert_not_called()


def test_fire_members_empty_list():
    """fire_members raises RetriableError for empty names list."""
    tool = TeamTool()
    tool.observer(mock_observer())
    fire_members = tool.get_tools()[1]

    with pytest.raises(RetriableError, match="No names provided"):
        fire_members([])


def test_hire_members_invalid_role():
    """hire_members raises RetriableError for invalid role."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = []  # Empty catalog
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    with pytest.raises(RetriableError, match="cannot find agent card"):
        hire_members([MemberHire(role="InvalidRole")])


def test_hire_members_string_agent_class():
    """hire_members raises ValueError if get_agent_class() returns a string."""
    # Mock AgentCard with get_agent_class returning a string
    agent_card = Mock(spec=AgentCard)
    agent_card.role = "Developer"
    agent_card.can_be_hired = True  # the hire guard reads this (Story 30.1)
    agent_card.get_agent_class.return_value = "some.module.Agent"  # String instead of type

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = [agent_card]
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    # ValueError (not RetriableError) because LLM cannot fix configuration errors
    with pytest.raises(ValueError, match="is a string, not a type"):
        hire_members([MemberHire(role="Developer")])


def test_fire_members_tool_execution():
    """fire_members looks up address, stops via proxy_ask, calls on_fire hook."""
    member_address = Mock()
    member_address.name = "@Developer123"
    member_address.role = "Developer"

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team_member.return_value = member_address

    stop_proxy_mock = Mock()

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")

    def proxy_ask_side_effect(target, actor_type):
        if actor_type is Orchestrator:
            return orchestrator_mock
        if actor_type is Akgent:
            return stop_proxy_mock
        return Mock()

    observer_mock.proxy_ask.side_effect = proxy_ask_side_effect

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_members = tool.get_tools()[1]

    result = fire_members(["@Developer123"])

    assert "Developer123" in result
    assert "fired" in result.lower()
    orchestrator_mock.get_team_member.assert_called_once_with("@Developer123")
    observer_mock.proxy_ask.assert_any_call(member_address, Akgent)
    stop_proxy_mock.stop.assert_called_once()  # proxy-based stop called
    observer_mock.on_fire.assert_called_once()  # Hook called


def test_fire_members_not_found():
    """fire_members raises RetriableError if member not found."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team_member.return_value = None
    orchestrator_mock.get_team.return_value = [create_test_address("@Developer456", "Developer")]

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_members = tool.get_tools()[1]

    with pytest.raises(RetriableError, match="Fire errors"):
        fire_members(["@Developer123"])


def test_team_tool_get_system_prompts_default():
    """TeamTool.get_system_prompts() no longer serves roster/profiles (ADR-037)."""
    tool = TeamTool()
    tool.observer(mock_observer())

    prompts = tool.get_system_prompts()
    assert len(prompts) == 0


def test_team_tool_get_context_states_default() -> None:
    """TeamTool.get_context_states() returns roster + catalog providers by default."""
    tool = TeamTool()
    tool.observer(mock_observer())

    providers = tool.get_context_states()
    assert len(providers) == 2
    assert [p.__name__ for p in providers] == ["team_roster_state", "role_catalog_state"]


def test_team_tool_get_context_states_disabled() -> None:
    """TeamTool.get_context_states() excludes capabilities without LLM_CONTEXT."""
    tool = TeamTool(
        get_team_roster=GetTeamRoster(expose=set()),
        get_role_profiles=GetRoleProfiles(expose=set()),
    )
    tool.observer(mock_observer())

    providers = tool.get_context_states()
    assert len(providers) == 0


def test_team_members():
    """team_members returns formatted team members."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team.return_value = [
        create_test_address("@Manager", "Manager"),
        create_test_address("@Developer", "Developer"),
        create_test_address("#PlanningTool", "ToolActor"),  # Should be excluded
    ]

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    roster_command = tool.get_commands()[GetTeamRoster]

    result = roster_command()

    assert "Here is the team member list by name (and role):" in result
    assert "@Manager (role: Manager)" in result
    assert "[you]" in result  # Current agent marked
    assert "@Developer (role: Developer)" in result
    assert "#PlanningTool" not in result  # Tool actors excluded


def test_team_members_empty():
    """team_members returns empty string if no members."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    roster_command = tool.get_commands()[GetTeamRoster]

    result = roster_command()
    assert result == ""


def test_team_roles():
    """team_roles lists every role with its skills and its hireability marker."""
    card1 = AgentCard(
        agent_class=Mock,
        description="Writes code",
        skills=["python", "testing"],
        config=BaseConfig(name="Developer", role="Developer"),
        can_be_hired=True,
    )
    card2 = AgentCard(
        agent_class=Mock,
        description="Tests code",
        skills=["selenium", "pytest"],
        config=BaseConfig(name="Tester", role="Tester"),
        can_be_hired=False,
    )

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_agent_catalog.return_value = [card1, card2]

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    profiles_command = tool.get_commands()[GetRoleProfiles]

    result = profiles_command()

    assert "Here is the team role list:" in result
    assert "- Developer: Writes code (Skills: python, testing) [hireable]" in result
    assert "- Tester: Tests code (Skills: selenium, pytest) [not hireable]" in result


def test_team_roles_empty():
    """team_roles returns empty string if no roles."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_agent_catalog.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    profiles_command = tool.get_commands()[GetRoleProfiles]

    result = profiles_command()
    assert result == ""


def test_hire_members_custom_instructions():
    """HireTeamMembers.instructions appended to docstring."""
    tool = TeamTool(
        hire_team_members=HireTeamMember(instructions="Only hire when explicitly requested.")
    )
    tool.observer(mock_observer())

    hire_members = tool.get_tools()[0]
    assert hire_members.__doc__ is not None
    assert "Only hire when explicitly requested" in hire_members.__doc__


def test_fire_members_custom_instructions():
    """FireTeamMembers.instructions appended to docstring."""
    tool = TeamTool(
        fire_team_members=FireTeamMember(instructions="Only fire when explicitly requested.")
    )
    tool.observer(mock_observer())

    fire_members = tool.get_tools()[1]
    assert fire_members.__doc__ is not None
    assert "Only fire when explicitly requested" in fire_members.__doc__


def test_hire_members_batch_with_multiple_errors():
    """hire_members collects all errors before raising."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = []  # Empty catalog - no cards found
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    # Try to hire multiple invalid roles
    with pytest.raises(RetriableError) as exc_info:
        hire_members([MemberHire(role="InvalidRole1"), MemberHire(role="InvalidRole2")])

    # Should contain both errors
    error_msg = str(exc_info.value)
    assert "Hire errors" in error_msg
    assert "InvalidRole1" in error_msg
    assert "InvalidRole2" in error_msg


def test_hire_members_batch_partial_success():
    """hire_members continues on errors and hires valid roles."""
    agent_card = Mock(spec=AgentCard)
    agent_card.role = "Developer"
    agent_card.agent_class = Mock
    agent_card.can_be_hired = True  # the hire guard reads this (Story 30.1)
    agent_card.get_config_copy.return_value = Mock(spec=BaseConfig)

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = [agent_card]
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.proxy_ask.return_value = orchestrator_mock
    observer_mock.createActor.return_value = create_test_address("@Developer123", "Developer")

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    # Mix valid and invalid roles
    with pytest.raises(RetriableError) as exc_info:
        hire_members([MemberHire(role="Developer"), MemberHire(role="InvalidRole")])

    # Should have hired the valid one before failing
    assert observer_mock.createActor.call_count == 1
    # Error should mention partial success and the invalid role
    assert "Partial success" in str(exc_info.value)
    assert "InvalidRole" in str(exc_info.value)


def test_fire_members_batch_with_multiple_errors():
    """fire_members collects all errors before raising."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team_member.return_value = None
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_members = tool.get_tools()[1]

    # Try to fire multiple non-existent members
    with pytest.raises(RetriableError) as exc_info:
        fire_members(["@NonExistent1", "@NonExistent2"])

    # Should contain both errors
    error_msg = str(exc_info.value)
    assert "Fire errors" in error_msg
    assert "NonExistent1" in error_msg
    assert "NonExistent2" in error_msg


def test_fire_members_batch_partial_success():
    """fire_members continues on errors and fires valid members via proxy-based stop."""
    valid_address = Mock()
    valid_address.name = "@Valid123"
    valid_address.role = "Developer"

    orchestrator_mock = _orchestrator_mock()

    def get_member_side_effect(name):
        if name == "@Valid123":
            return valid_address
        return None

    orchestrator_mock.get_team_member.side_effect = get_member_side_effect
    orchestrator_mock.get_team.return_value = []

    stop_proxy_mock = Mock()

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")

    def proxy_ask_side_effect(target, actor_type):
        if actor_type is Orchestrator:
            return orchestrator_mock
        if actor_type is Akgent:
            return stop_proxy_mock
        return Mock()

    observer_mock.proxy_ask.side_effect = proxy_ask_side_effect

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_members = tool.get_tools()[1]

    # Mix valid and invalid members
    with pytest.raises(RetriableError) as exc_info:
        fire_members(["@Valid123", "@NonExistent"])

    # Should have stopped the valid one via proxy-based stop
    observer_mock.proxy_ask.assert_any_call(valid_address, Akgent)
    stop_proxy_mock.stop.assert_called_once()
    # Error should mention partial success and the invalid member
    assert "Partial success" in str(exc_info.value)
    assert "NonExistent" in str(exc_info.value)


# ── Command tests ──────────────────────────────────────────────────────────


def test_team_tool_get_commands_default():
    """TeamTool.get_commands() returns dict keyed by param class with 4 commands.

    ``GetTeamActivity`` is off by default, so it is absent until opted in.
    """
    tool = TeamTool()
    tool.observer(mock_observer())

    commands = tool.get_commands()
    assert len(commands) == 4
    assert HireTeamMember in commands
    assert FireTeamMember in commands
    assert GetTeamRoster in commands
    assert GetRoleProfiles in commands
    assert GetTeamActivity not in commands
    assert all(callable(c) for c in commands.values())


def test_team_tool_get_commands_with_team_activity_enabled():
    """Opting in registers the team_activity command alongside the defaults."""
    tool = TeamTool(get_team_activity=True)
    tool.observer(mock_observer())

    commands = tool.get_commands()
    assert set(commands) == {
        HireTeamMember,
        FireTeamMember,
        GetTeamRoster,
        GetRoleProfiles,
        GetTeamActivity,
    }


def test_team_tool_get_commands_disabled():
    """TeamTool.get_commands() excludes fully disabled capabilities."""
    tool = TeamTool(
        hire_team_members=False,
        fire_team_members=False,
        get_team_roster=False,
        get_role_profiles=False,
        get_team_activity=False,
    )
    tool.observer(mock_observer())

    commands = tool.get_commands()
    assert commands == {}


def test_team_tool_get_commands_partial():
    """TeamTool.get_commands() respects per-capability expose sets."""
    tool = TeamTool(
        hire_team_members=HireTeamMember(expose={TOOL_CALL}),  # no command
        fire_team_members=True,  # default includes command
        get_team_activity=False,
    )
    tool.observer(mock_observer())

    commands = tool.get_commands()
    # hire excluded (no command in expose), fire + roster + profiles = 3
    assert len(commands) == 3
    assert HireTeamMember not in commands
    assert FireTeamMember in commands


def test_hire_member_command_execution():
    """hire_member command hires a single member and returns (name, address)."""
    agent_card = Mock(spec=AgentCard)
    agent_card.role = "Developer"
    agent_card.agent_class = Mock
    agent_card.can_be_hired = True  # the hire guard reads this (Story 30.1)

    config_mock = Mock(spec=BaseConfig)
    agent_card.get_config_copy.return_value = config_mock

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_agent_catalog.return_value = [agent_card]
    orchestrator_mock.get_team.return_value = []

    address = create_test_address("@Developer123", "Developer")

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.proxy_ask.return_value = orchestrator_mock
    observer_mock.createActor.return_value = address

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    result = hire_member("Developer")

    assert isinstance(result, ActorAddress)
    assert result.name == "@Developer123"
    observer_mock.createActor.assert_called_once()
    observer_mock.on_hire.assert_called_once()


def test_hire_member_command_with_name():
    """hire_member command uses provided name."""
    agent_card = Mock(spec=AgentCard)
    agent_card.role = "Developer"
    agent_card.agent_class = Mock
    agent_card.can_be_hired = True  # the hire guard reads this (Story 30.1)

    config_mock = Mock(spec=BaseConfig)
    agent_card.get_config_copy.return_value = config_mock

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_agent_catalog.return_value = [agent_card]
    orchestrator_mock.get_team.return_value = []

    address = create_test_address("@MyDev", "Developer")

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.proxy_ask.return_value = orchestrator_mock
    observer_mock.createActor.return_value = address

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    result = hire_member("Developer", "@MyDev")

    assert result.name == "@MyDev"
    observer_mock.createActor.assert_called_once()


def test_hire_member_command_invalid_role():
    """hire_member command raises RetriableError for invalid role."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = ["Developer"]
    orchestrator_mock.get_agent_catalog.return_value = []
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(RetriableError, match="cannot find agent card"):
        hire_member("InvalidRole")


def test_fire_member_command_execution():
    """fire_member command fires a single member via proxy-based stop."""
    member_address = Mock()
    member_address.name = "@Developer123"
    member_address.role = "Developer"

    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team_member.return_value = member_address

    stop_proxy_mock = Mock()

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")

    def proxy_ask_side_effect(target, actor_type):
        if actor_type is Orchestrator:
            return orchestrator_mock
        if actor_type is Akgent:
            return stop_proxy_mock
        return Mock()

    observer_mock.proxy_ask.side_effect = proxy_ask_side_effect

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_member = tool.get_commands()[FireTeamMember]

    result = fire_member("@Developer123")

    assert "Developer123" in result
    assert "fired" in result.lower()
    observer_mock.proxy_ask.assert_any_call(member_address, Akgent)
    stop_proxy_mock.stop.assert_called_once()  # proxy-based stop called
    observer_mock.on_fire.assert_called_once()


def test_fire_member_command_not_found():
    """fire_member command raises RetriableError if member not found."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_team_member.return_value = None
    orchestrator_mock.get_team.return_value = [create_test_address("@Developer456", "Developer")]

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.proxy_ask.return_value = orchestrator_mock

    tool = TeamTool()
    tool.observer(observer_mock)
    fire_member = tool.get_commands()[FireTeamMember]

    with pytest.raises(RetriableError, match="Fire error"):
        fire_member("@Developer123")


# --- Hire guard: can_be_hired (Story 30.1) --------------------------------------------
#
# These specs build REAL AgentCard instances rather than Mock(spec=AgentCard): the guard
# reads can_be_hired, and a mock's attribute policy — not the model's semantics — would
# decide whether the guard fires at all.


def hireable_card(role: str, *, can_be_hired: bool) -> AgentCard:
    """Build a real AgentCard for the hire-guard specs."""
    return AgentCard(
        agent_class=Mock,
        description=f"{role} profile",
        config=BaseConfig(name=role, role=role),
        can_be_hired=can_be_hired,
    )


def hire_guard_observer(catalog: list[AgentCard]) -> Mock:
    """Observer whose orchestrator serves *catalog* and an empty team."""
    orchestrator_mock = _orchestrator_mock()
    orchestrator_mock.get_available_roles.return_value = [card.role for card in catalog]
    orchestrator_mock.get_agent_catalog.return_value = catalog
    orchestrator_mock.get_team.return_value = []

    observer_mock = Mock(spec=TeamManagementToolObserver)
    observer_mock.orchestrator = create_test_address("@Orchestrator", "Orchestrator")
    observer_mock.myAddress = create_test_address("@Manager", "Manager")
    observer_mock.proxy_ask.return_value = orchestrator_mock
    observer_mock.createActor.return_value = create_test_address("@Developer123", "Developer")
    return observer_mock


def test_hire_members_refuses_non_hireable_role():
    """A card with can_be_hired=False is refused before any actor is created (AC #1, #2)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    with pytest.raises(RoleNotHireableError) as exc_info:
        hire_members([MemberHire(role="Manager")])

    message = str(exc_info.value)
    assert "Manager" in message
    assert "Developer" in message  # the hireable roles are advertised
    observer_mock.createActor.assert_not_called()
    observer_mock.on_hire.assert_not_called()
    # No orchestrator round trip: get_available_roles() is the unfiltered key list
    # and no longer reaches ANY hire message. See the invariant spec below, which
    # covers the miss branch this one cannot reach.
    observer_mock.proxy_ask.return_value.get_available_roles.assert_not_called()


def test_hire_members_refusal_lists_only_hireable_roles():
    """The refusal advertises the hireable roles, not the whole roster (AC #2)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
        hireable_card("Reviewer", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    with pytest.raises(RoleNotHireableError) as exc_info:
        hire_members([MemberHire(role="Manager")])

    message = str(exc_info.value)
    assert "['Developer']" in message
    assert "Reviewer" not in message


def test_hire_members_refusal_and_miss_read_differently():
    """A refusal is not described as a missing agent card (AC #3)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    tool = TeamTool()
    tool.observer(hire_guard_observer(catalog))
    hire_members = tool.get_tools()[0]

    with pytest.raises(RoleNotHireableError) as refused:
        hire_members([MemberHire(role="Manager")])
    with pytest.raises(RetriableError) as missed:
        hire_members([MemberHire(role="Nonexistent")])

    assert "cannot find agent card" not in str(refused.value)
    assert "cannot find agent card" in str(missed.value)
    assert not isinstance(missed.value, RoleNotHireableError)


# --- The miss message advertises the hireable roles (Story 30.2, AC #10) ----------------
#
# Five older specs assert only the sentence stem of this message, so they stay green
# whichever list it carries. These three are what pin the list, the label, and the
# absence of the orchestrator round trip.


def test_hire_members_miss_lists_only_hireable_roles():
    """A missing card advertises the hireable roles, never the unfiltered roster."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    with pytest.raises(RetriableError) as exc_info:
        hire_members([MemberHire(role="Nonexistent")])

    message = str(exc_info.value)
    assert "cannot find agent card(s) for role 'Nonexistent'" in message
    assert "Hireable roles: ['Developer']" in message
    assert "Available roles:" not in message
    assert "Manager" not in message  # exists in the catalog, but cannot be hired


def test_hire_member_command_miss_lists_only_hireable_roles():
    """The command path's miss message narrows identically — it is the other entry point."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(RetriableError) as exc_info:
        hire_member("Nonexistent")

    message = str(exc_info.value)
    assert "cannot find agent card for role 'Nonexistent'" in message
    assert "Hireable roles: ['Developer']" in message
    assert "Available roles:" not in message
    assert "Manager" not in message


def test_hire_path_never_calls_get_available_roles():
    """The invariant behind both messages: no hire failure round-trips the orchestrator."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(RetriableError):
        # a miss and a refusal in one batch
        hire_members([MemberHire(role="Nonexistent"), MemberHire(role="Manager")])
    with pytest.raises(RetriableError):
        hire_member("Nonexistent")
    with pytest.raises(RoleNotHireableError):
        hire_member("Manager")

    observer_mock.proxy_ask.return_value.get_available_roles.assert_not_called()


def test_role_not_hireable_error_is_retriable():
    """The refusal stays inside the RetriableError hierarchy ToolFactory wraps (AC #3)."""
    assert issubclass(RoleNotHireableError, RetriableError)


def test_hire_member_command_refuses_non_hireable_role():
    """The command call path refuses identically — it is the second entry point (AC #5)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(RoleNotHireableError) as exc_info:
        hire_member("Manager")

    message = str(exc_info.value)
    assert "Manager" in message
    assert "['Developer']" in message
    observer_mock.createActor.assert_not_called()
    observer_mock.on_hire.assert_not_called()


def test_hire_members_still_hires_a_hireable_role():
    """can_be_hired=True hires exactly as before (AC #4)."""
    observer_mock = hire_guard_observer([hireable_card("Developer", can_be_hired=True)])

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    result = hire_members([MemberHire(role="Developer")])

    assert "Members hired:" in result
    assert "@Developer123" in result
    observer_mock.createActor.assert_called_once()
    observer_mock.on_hire.assert_called_once()


def test_hire_member_command_still_hires_a_hireable_role():
    """The command path still hires a hireable role, name and hooks unchanged (AC #4)."""
    observer_mock = hire_guard_observer([hireable_card("Developer", can_be_hired=True)])

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    result = hire_member("Developer", "@MyDev")

    assert result.name == "@Developer123"  # the observer's stubbed address
    config = observer_mock.createActor.call_args.kwargs["config"]
    assert config.name == "@MyDev"
    assert config.role == "Developer"
    observer_mock.on_hire.assert_called_once()


def test_hire_members_partial_success_reports_a_refusal_as_a_refusal():
    """One hired, one refused: partial success, and the refusal is not a missing card (AC #6)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock = hire_guard_observer(catalog)

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    # Every failure here is a refusal, so the aggregate keeps the typed error even
    # though one role was hired.
    with pytest.raises(RoleNotHireableError) as exc_info:
        hire_members([MemberHire(role="Developer"), MemberHire(role="Manager")])

    message = str(exc_info.value)
    assert "Partial success - Members hired: ['@Developer123']" in message
    assert "Manager" in message
    assert "cannot find agent card" not in message
    assert observer_mock.createActor.call_count == 1


def test_hire_members_reports_missing_and_refused_separately():
    """A miss and a refusal in one call are reported in their own terms (AC #7)."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    tool = TeamTool()
    tool.observer(hire_guard_observer(catalog))
    hire_members = tool.get_tools()[0]

    with pytest.raises(RetriableError) as exc_info:
        hire_members([MemberHire(role="Nonexistent"), MemberHire(role="Manager")])

    message = str(exc_info.value)
    assert "cannot find agent card(s) for role 'Nonexistent'" in message
    assert "cannot find agent card(s) for role 'Manager'" not in message
    assert "role 'Manager' cannot be hired" in message
    # A mixed batch is NOT a pure refusal: flattening it to RoleNotHireableError would
    # tell a caller every failure was a policy refusal when one was a genuine miss.
    assert not isinstance(exc_info.value, RoleNotHireableError)


def test_hire_member_command_rejects_an_empty_name():
    """Explicit-name validation is unchanged: a blank name is refused (AC #4)."""
    observer_mock = hire_guard_observer([hireable_card("Developer", can_be_hired=True)])

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(RetriableError, match="member name cannot be empty"):
        hire_member("Developer", "   ")

    observer_mock.createActor.assert_not_called()


def test_hire_member_command_rejects_a_non_string_name():
    """Explicit-name validation is unchanged: a non-string name is refused (AC #4)."""
    observer_mock = hire_guard_observer([hireable_card("Developer", can_be_hired=True)])

    tool = TeamTool()
    tool.observer(observer_mock)
    hire_member = tool.get_commands()[HireTeamMember]

    with pytest.raises(MemberNameRefusedError, match="member name must be a string"):
        hire_member("Developer", 42)

    observer_mock.createActor.assert_not_called()
    observer_mock.proxy_ask.return_value.reserve_member_name.assert_not_called()


# --- Member names and the reservation (Story 71.1) ---------------------------------------
#
# The orchestrator fake below reserves with real set semantics and logs every reserve,
# createActor and release in one list, so the order of the three is asserted, not
# inferred. The real-orchestrator specs live in test_team_hire_reservation.py.


def reservation_observer(
    catalog: list[AgentCard], taken: tuple[str, ...] = ()
) -> tuple[Mock, list[tuple[str, str]]]:
    """An observer whose orchestrator reserves names like the real one, logging every call.

    Args:
        catalog: The agent cards the orchestrator serves.
        taken: Names the orchestrator already holds (members or reservations).

    Returns:
        The observer, and the shared ``(call, name)`` log.
    """
    observer_mock = hire_guard_observer(catalog)
    orchestrator_mock = observer_mock.proxy_ask.return_value
    reserved = set(taken)
    log: list[tuple[str, str]] = []

    def reserve(name: str) -> bool:
        log.append(("reserve", name))
        if name in reserved:
            return False
        reserved.add(name)
        return True

    def release(name: str) -> None:
        log.append(("release", name))
        reserved.discard(name)

    def create(actor_class: type, *, config: BaseConfig) -> ActorAddress:
        log.append(("createActor", config.name))
        return create_test_address(config.name, config.role)

    orchestrator_mock.reserve_member_name.side_effect = reserve
    orchestrator_mock.release_member_name.side_effect = release
    observer_mock.createActor.side_effect = create
    return observer_mock, log


def _developer_catalog() -> list[AgentCard]:
    """A catalog holding one hireable role, Developer."""
    return [hireable_card("Developer", can_be_hired=True)]


def test_a_generated_name_is_reserved_then_created_then_released() -> None:
    """AC 3: name=None hires @Developer<3 digits>, reserved before createActor, released after."""
    observer_mock, log = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    result = tool.get_tools()[0]([MemberHire(role="Developer")])

    hired = observer_mock.createActor.call_args.kwargs["config"].name
    assert re.fullmatch(r"@Developer[1-9]\d\d", hired), hired
    assert result == f"Members hired: ['{hired}']"
    assert log == [("reserve", hired), ("createActor", hired), ("release", hired)]


def test_a_taken_generated_name_moves_on_to_the_next_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused generated name is never released; only the reserved one is."""
    monkeypatch.setattr("akgentic.tool.team.team.random.randint", lambda _low, _high: 500)
    observer_mock, log = reservation_observer(_developer_catalog(), taken=("@Developer500",))
    tool = TeamTool()
    tool.observer(observer_mock)

    tool.get_tools()[0]([MemberHire(role="Developer")])

    assert log == [
        ("reserve", "@Developer500"),
        ("reserve", "@Developer501"),
        ("createActor", "@Developer501"),
        ("release", "@Developer501"),
    ]


@pytest.mark.parametrize(
    ("requested", "hired"),
    [
        ("  Braking  ", "@Braking"),
        ("@Braking", "@Braking"),
        (" @Braking\t", "@Braking"),
        ("Brake-Lead", "@Brake-Lead"),
    ],
)
def test_an_explicit_name_is_stripped_and_prefixed(requested: str, hired: str) -> None:
    """AC 4: strip, then '@' when missing; '-' stays allowed. Same on both call paths."""
    for via in ("tool", "command"):
        observer_mock, log = reservation_observer(_developer_catalog())
        tool = TeamTool()
        tool.observer(observer_mock)

        if via == "tool":
            tool.get_tools()[0]([MemberHire(role="Developer", name=requested)])
        else:
            tool.get_commands()[HireTeamMember]("Developer", requested)

        assert log == [("reserve", hired), ("createActor", hired), ("release", hired)], via


@pytest.mark.parametrize(
    ("requested", "rule"),
    [
        ("", "member name cannot be empty"),
        ("   ", "member name cannot be empty"),
        ("@", "member name cannot be empty"),
        (" @ ", "member name cannot be empty"),
        ("#Tool", "member name '#Tool' cannot start with '#'"),
        ("Bad Name", "member name 'Bad Name' cannot contain whitespace"),
        ("Bad\tName", "member name 'Bad\tName' cannot contain whitespace"),
        ("@Bad\u00a0Name", "member name '@Bad\u00a0Name' cannot contain whitespace"),
    ],
)
def test_a_name_breaking_a_rule_is_refused_before_any_reservation(
    requested: str, rule: str
) -> None:
    """AC 4: each rule is a MemberNameRefusedError naming the rule; nothing is reserved."""
    observer_mock, log = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(MemberNameRefusedError) as exc_info:
        tool.get_commands()[HireTeamMember]("Developer", requested)

    assert isinstance(exc_info.value, RetriableError)
    assert exc_info.value.rule.startswith(rule), exc_info.value.rule
    assert str(exc_info.value) == f"Hire error - {exc_info.value.rule}."
    assert log == []
    observer_mock.createActor.assert_not_called()


def test_a_taken_explicit_name_is_refused_and_never_released() -> None:
    """AC 6: a refused reserve raises naming the name, creates nothing and releases nothing.

    Release does not check ownership: releasing a name this hire never reserved would
    free the reservation of whoever holds it.
    """
    observer_mock, log = reservation_observer(_developer_catalog(), taken=("@Taken",))
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(MemberNameRefusedError, match="member name '@Taken' is already taken"):
        tool.get_commands()[HireTeamMember]("Developer", "Taken")

    assert log == [("reserve", "@Taken")]
    observer_mock.proxy_ask.return_value.release_member_name.assert_not_called()
    observer_mock.on_hire.assert_not_called()


def test_a_failing_create_actor_releases_the_name_and_propagates() -> None:
    """AC 6: the release sits in a finally, so a raising createActor still frees the name."""
    observer_mock, log = reservation_observer(_developer_catalog())
    observer_mock.createActor.side_effect = RuntimeError("actor start failed")
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(RuntimeError, match="actor start failed"):
        tool.get_commands()[HireTeamMember]("Developer", "@Doomed")

    assert log == [("reserve", "@Doomed"), ("release", "@Doomed")]
    observer_mock.on_hire.assert_not_called()


def test_no_team_scan_backs_up_the_reservation() -> None:
    """AC 6: the reservation is the only uniqueness check — no get_team() beside it."""
    observer_mock, _ = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    tool.get_tools()[0]([MemberHire(role="Developer", name="@A"), MemberHire(role="Developer")])
    tool.get_commands()[HireTeamMember]("Developer", "@B")

    observer_mock.proxy_ask.return_value.get_team.assert_not_called()


def test_three_failure_kinds_get_three_sentences_after_a_partial_success() -> None:
    """AC 11: a miss, a role refusal and a name refusal each get their own sentence."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock, _ = reservation_observer(catalog, taken=("@X",))
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(RetriableError) as exc_info:
        tool.get_tools()[0](
            [
                MemberHire(role="Developer", name="@Hired"),
                MemberHire(role="Nonexistent"),
                MemberHire(role="Manager"),
                MemberHire(role="Developer", name="@X"),
            ]
        )

    assert type(exc_info.value) is RetriableError  # neither role nor name refusal alone
    message = str(exc_info.value)
    assert message.startswith("Partial success - Members hired: ['@Hired']. ")
    sentences = message.split("Hire errors - ")[1:]
    assert len(sentences) == 3, message
    missing, refused, named = sentences
    assert missing.startswith("cannot find agent card(s) for role 'Nonexistent'.")
    assert refused.startswith("role 'Manager' cannot be hired.")
    assert named == (
        "member name(s) refused: '@X' (role 'Developer'): member name '@X' is already taken."
    )


def test_a_name_refusal_alone_is_not_a_role_refusal() -> None:
    """AC 11: a role refusal plus a name refusal is a plain RetriableError."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock, _ = reservation_observer(catalog, taken=("@X",))
    tool = TeamTool()
    tool.observer(observer_mock)
    hire_members = tool.get_tools()[0]

    with pytest.raises(RetriableError) as mixed:
        hire_members([MemberHire(role="Manager"), MemberHire(role="Developer", name="@X")])
    with pytest.raises(RetriableError) as names_only:
        hire_members([MemberHire(role="Developer", name="Bad Name")])

    assert type(mixed.value) is RetriableError
    assert type(names_only.value) is RetriableError
    assert "Hireable roles" not in str(names_only.value)  # the role was fine
    assert "'Bad Name' (role 'Developer'): member name 'Bad Name' cannot contain whitespace" in (
        str(names_only.value)
    )


def test_a_misspelt_member_key_is_refused_by_the_tool_validator() -> None:
    """AC 1: an undeclared key inside a member fails validation instead of being dropped."""
    tool = TeamTool()
    tool.observer(mock_observer())
    validator = Tool(tool.get_tools()[0]).function_schema.validator

    validator.validate_python({"members": [{"role": "Developer", "name": "@X"}]})
    with pytest.raises(ValidationError):
        validator.validate_python({"members": [{"role": "Developer", "nmae": "@X"}]})
    with pytest.raises(ValidationError):
        validator.validate_python({"roles": ["Developer"]})


def test_member_name_refused_error_is_retriable() -> None:
    """The name refusal stays inside the RetriableError hierarchy ToolFactory wraps."""
    assert issubclass(MemberNameRefusedError, RetriableError)
    assert not issubclass(MemberNameRefusedError, RoleNotHireableError)


# --- Member descriptions (Story 71.2) ----------------------------------------------------
#
# The description is validated in the one hire guard, before any reservation, written to
# the hired member's config, echoed in the hire result, and read back into the roster from
# get_member_descriptions() joined on agent_id. The real-orchestrator spec lives in
# test_team_hire_reservation.py.


@pytest.mark.parametrize(
    ("requested", "stored"),
    [
        ("  Braking system x Urban commute  ", "Braking system x Urban commute"),
        ("a\nb", "a b"),
        ("a\r\nb", "a b"),
        ("a\n\nb", "a  b"),  # one space per line break
        ("a \t b", "a \t b"),  # no other whitespace is collapsed
        ("x" * 120, "x" * 120),  # the limit itself is allowed
        (" " + "x" * 120, "x" * 120),  # 121 characters that strip to 120
        ("x" * 60 + "\r\n" + "x" * 59, "x" * 60 + " " + "x" * 59),  # 121 that fold to 120
        ("", ""),
    ],
)
def test_a_description_is_stripped_and_folded_on_both_paths(requested: str, stored: str) -> None:
    """AC 3, 4: the folded text reaches the created config, after a normal reservation."""
    for via in ("tool", "command"):
        observer_mock, log = reservation_observer(_developer_catalog())
        tool = TeamTool()
        tool.observer(observer_mock)

        if via == "tool":
            tool.get_tools()[0]([MemberHire(role="Developer", name="@D", description=requested)])
        else:
            tool.get_commands()[HireTeamMember]("Developer", "@D", requested)

        config = observer_mock.createActor.call_args.kwargs["config"]
        assert config.description == stored, via
        assert log == [("reserve", "@D"), ("createActor", "@D"), ("release", "@D")], via


@pytest.mark.parametrize(
    ("requested", "rule"),
    [
        ("x" * 121, "member description is 121 characters; the limit is 120"),
        ("a\n" + "x" * 120, "member description is 122 characters; the limit is 120"),
        (42, "member description must be a string"),
    ],
)
def test_a_description_breaking_a_rule_is_refused_before_any_reservation(
    requested: object, rule: str
) -> None:
    """AC 3: a refused description reserves, creates and releases nothing."""
    observer_mock, log = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(MemberDescriptionRefusedError) as exc_info:
        tool.get_commands()[HireTeamMember]("Developer", "@D", requested)

    assert isinstance(exc_info.value, RetriableError)
    assert exc_info.value.rule == rule
    assert str(exc_info.value) == f"Hire error - {rule}."
    assert log == []
    observer_mock.on_hire.assert_not_called()


def test_a_hire_without_a_description_overwrites_the_card_default() -> None:
    """AC 4: a card's config.description belongs to its declared member, not to every hire."""
    card = AgentCard(
        agent_class=Mock,
        description="Developer profile",
        config=BaseConfig(name="Developer", role="Developer", description="The one lead"),
        can_be_hired=True,
    )
    observer_mock, _ = reservation_observer([card])
    tool = TeamTool()
    tool.observer(observer_mock)

    tool.get_commands()[HireTeamMember]("Developer", "@D")
    undescribed = observer_mock.createActor.call_args.kwargs["config"]
    tool.get_tools()[0]([MemberHire(role="Developer", name="@E", description="Braking")])
    described = observer_mock.createActor.call_args.kwargs["config"]

    assert undescribed.description == ""
    assert described.description == "Braking"
    assert card.config.description == "The one lead"  # the card itself is untouched


def test_an_undescribed_hire_result_is_byte_identical() -> None:
    """AC 5: a call that describes nobody returns exactly what it returned before."""
    observer_mock, _ = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    result = tool.get_tools()[0](
        [
            MemberHire(role="Developer", name="@BrakingConnector"),
            MemberHire(role="Developer", name="@Tester417"),
        ]
    )

    assert result == "Members hired: ['@BrakingConnector', '@Tester417']"


def test_a_described_hire_is_listed_with_its_folded_description() -> None:
    """AC 5: ``@Name (description)``, the description as stored; others unchanged."""
    observer_mock, _ = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    result = tool.get_tools()[0](
        [
            MemberHire(
                role="Developer",
                name="@BrakingConnector",
                description="  Braking system x\nUrban commute ",
            ),
            MemberHire(role="Developer", name="@Tester417"),
        ]
    )

    assert result == (
        "Members hired: ['@BrakingConnector (Braking system x Urban commute)', '@Tester417']"
    )


def test_a_description_refusal_gets_its_own_sentence() -> None:
    """AC 11: never the missing-card sentence, never a role list, partial prefix kept."""
    observer_mock, _ = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(RetriableError) as exc_info:
        tool.get_tools()[0](
            [
                MemberHire(role="Developer", name="@Hired", description="Braking"),
                MemberHire(role="Developer", name="@Braking", description="x" * 134),
                MemberHire(role="Nonexistent"),
            ]
        )

    assert type(exc_info.value) is RetriableError
    message = str(exc_info.value)
    assert message.startswith("Partial success - Members hired: ['@Hired (Braking)']. ")
    sentences = message.split("Hire errors - ")[1:]
    assert len(sentences) == 2, message
    missing, described = sentences
    assert missing == (
        "cannot find agent card(s) for role 'Nonexistent'. Hireable roles: ['Developer'] "
    )
    assert described == (
        "member description(s) refused: role 'Developer' (name '@Braking'): "
        "member description is 134 characters; the limit is 120."
    )


def test_an_unnamed_description_refusal_is_keyed_by_role_alone() -> None:
    """AC 11: a member hired without a name is keyed by its role, never by ``'None'``."""
    observer_mock, log = reservation_observer(_developer_catalog())
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(RetriableError) as exc_info:
        tool.get_tools()[0]([MemberHire(role="Developer", description="x" * 121)])

    assert type(exc_info.value) is RetriableError
    assert str(exc_info.value) == (
        "Hire errors - member description(s) refused: role 'Developer': "
        "member description is 121 characters; the limit is 120."
    )
    assert log == []  # not even a generated name was reserved


def test_a_role_refusal_plus_a_description_refusal_is_not_a_role_refusal() -> None:
    """AC 11: the aggregate is typed only when every failure is a role refusal."""
    catalog = [
        hireable_card("Developer", can_be_hired=True),
        hireable_card("Manager", can_be_hired=False),
    ]
    observer_mock, _ = reservation_observer(catalog)
    tool = TeamTool()
    tool.observer(observer_mock)

    with pytest.raises(RetriableError) as exc_info:
        tool.get_tools()[0](
            [MemberHire(role="Manager"), MemberHire(role="Developer", description="x" * 121)]
        )

    assert type(exc_info.value) is RetriableError
    assert str(exc_info.value) == (
        "Hire errors - role 'Manager' cannot be hired. Hireable roles: ['Developer'] "
        "Hire errors - member description(s) refused: role 'Developer': "
        "member description is 121 characters; the limit is 120."
    )


def _described_team_observer() -> tuple[Mock, ActorAddressProxy, ActorAddressProxy]:
    """An observer whose team holds one described member and one undescribed one."""
    observer_mock = mock_observer()
    braking = create_test_address("@Braking", "Connector")
    tester = create_test_address("@Tester417", "Tester")
    orchestrator_mock = observer_mock.proxy_ask.return_value
    orchestrator_mock.get_team.return_value = [braking, tester]
    orchestrator_mock.get_member_descriptions.return_value = {
        braking.agent_id: "Braking system x Urban commute"
    }
    return observer_mock, braking, tester


def test_the_roster_reads_the_team_before_the_descriptions() -> None:
    """AC 6: get_team() first, so no member is ever announced before its description."""
    observer_mock, _, _ = _described_team_observer()
    orchestrator_mock = observer_mock.proxy_ask.return_value
    tool = TeamTool()
    tool.observer(observer_mock)

    tool.get_context_states()[0]()
    tool.get_commands()[GetTeamRoster]()

    reads = [
        name
        for name, _args, _kwargs in orchestrator_mock.mock_calls
        if name in ("get_team", "get_member_descriptions")
    ]
    assert reads == ["get_team", "get_member_descriptions"] * 2


def test_the_roster_joins_descriptions_on_agent_id() -> None:
    """AC 6, 7: a member in the answer is described, one absent from it is not."""
    observer_mock, _, _ = _described_team_observer()
    tool = TeamTool()
    tool.observer(observer_mock)

    state = tool.get_context_states()[0]()
    rendered = tool.get_commands()[GetTeamRoster]()

    assert isinstance(state, TeamRosterState)
    assert state.members == [
        TeamMemberRow(
            name="@Braking",
            role="Connector",
            is_self=False,
            description="Braking system x Urban commute",
        ),
        TeamMemberRow(name="@Tester417", role="Tester", is_self=False),
    ]
    assert rendered == (
        "**Here is the team member list by name (and role):**\n"
        "@Braking (role: Connector): Braking system x Urban commute\n"
        "@Tester417 (role: Tester)"
    )


def test_a_description_keyed_by_a_string_id_does_not_join() -> None:
    """The answer is keyed by UUID, as ``agent_id`` is; a ``str`` key matches nobody."""
    observer_mock, braking, _ = _described_team_observer()
    observer_mock.proxy_ask.return_value.get_member_descriptions.return_value = {
        str(braking.agent_id): "Braking system x Urban commute"
    }
    tool = TeamTool()
    tool.observer(observer_mock)

    state = tool.get_context_states()[0]()

    assert isinstance(state, TeamRosterState)
    assert [member.description for member in state.members] == ["", ""]


def test_member_description_refused_error_is_retriable() -> None:
    """The description refusal stays inside the RetriableError hierarchy ToolFactory wraps."""
    assert issubclass(MemberDescriptionRefusedError, RetriableError)
    assert not issubclass(MemberDescriptionRefusedError, RoleNotHireableError)
    assert not issubclass(MemberDescriptionRefusedError, MemberNameRefusedError)
