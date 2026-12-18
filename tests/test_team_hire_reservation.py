"""Member names against a real orchestrator: the reservation is the only uniqueness check.

Every spec here starts a real ``ActorSystem`` and a real ``Orchestrator``, because each
claim is about what the orchestrator does with concurrent hires, a fired member, or its
own name — a fake that answers ``reserve_member_name`` would assert the fake.

The observer is a minimal stand-in for an agent's: ``createActor`` delegates to the
orchestrator proxy (as ``tests/test_core_deferred_teardown.py`` does), so each hired
member is a real team member whose ``StartMessage`` the orchestrator records.

All threading, never asyncio, and every wait carries a timeout.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest
from akgentic.core.actor_address import ActorAddress
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent import Akgent, AkgentType
from akgentic.core.agent_card import AgentCard
from akgentic.core.agent_config import BaseConfig
from akgentic.core.messages import Message
from akgentic.core.orchestrator import Orchestrator

from akgentic.tool.errors import MemberNameRefusedError, RetriableError
from akgentic.tool.team import FireTeamMember, HireTeamMember, MemberHire, TeamTool

WAIT_S = 10.0
"""Upper bound on every wait: generous, since a passing run never comes near it."""


class PingMessage(Message):
    """A message a hired member answers with its own name."""


class _Member(Akgent):
    """The hired member: answers a ping with the name it was hired under."""

    def receiveMsg_PingMessage(self, msg: PingMessage) -> str:  # noqa: N802
        return self.config.name


def _card(role: str) -> AgentCard:
    return AgentCard(
        agent_class=_Member,
        description=f"{role} profile",
        config=BaseConfig(name=role, role=role),
        can_be_hired=True,
    )


@dataclass
class _Observer:
    """Structural ``TeamManagementToolObserver`` backed by a real orchestrator.

    ``before_create`` runs in the hiring thread just before the actor is created, so
    a test can hold one hire inside ``createActor`` while another runs.
    """

    system: ActorSystem
    orchestrator: ActorAddress
    before_create: Callable[[BaseConfig], None] | None = None
    hired: list[ActorAddress] = field(default_factory=list)

    @property
    def myAddress(self) -> ActorAddress:  # noqa: N802 — protocol member name
        return self.orchestrator

    def proxy_ask(
        self, actor: ActorAddress, actor_type: type[AkgentType], timeout: int | None = None
    ) -> AkgentType:
        return self.system.proxy_ask(actor, actor_type, timeout=timeout)

    def proxy_tell(self, actor: ActorAddress, actor_type: type[AkgentType]) -> AkgentType:
        return self.system.proxy_tell(actor, actor_type)

    def notify_event(self, event: object) -> None:
        """Unused here; present so the observer satisfies the protocol."""

    def createActor(  # noqa: N802
        self, actor_class: type[AkgentType], *, config: BaseConfig
    ) -> ActorAddress:
        if self.before_create is not None:
            self.before_create(config)
        orchestrator = self.system.proxy_ask(self.orchestrator, Orchestrator)
        return orchestrator.createActor(actor_class, config=config)

    def on_hire(self, address: ActorAddress) -> None:
        self.hired.append(address)

    def on_fire(self, address: ActorAddress) -> None:
        """Nothing to clean up here."""


@dataclass
class _Team:
    system: ActorSystem
    orchestrator: Orchestrator
    observer: _Observer
    tool: TeamTool

    @property
    def hire_members(self) -> Callable[..., str]:
        return self.tool.get_tools()[0]

    @property
    def hire_member(self) -> Callable[..., ActorAddress]:
        return self.tool.get_commands()[HireTeamMember]

    @property
    def fire_member(self) -> Callable[..., str]:
        return self.tool.get_commands()[FireTeamMember]

    def members_named(self, name: str) -> list[ActorAddress]:
        return [member for member in self.orchestrator.get_team() if member.name == name]


@pytest.fixture
def team() -> Iterator[_Team]:
    system = ActorSystem()
    try:
        orchestrator_address = system.createActor(
            Orchestrator, config=BaseConfig(name="@Orchestrator", role="Orchestrator")
        )
        orchestrator = system.proxy_ask(orchestrator_address, Orchestrator)
        orchestrator.register_agent_profiles([_card("Developer"), _card("Tester")])
        observer = _Observer(system, orchestrator_address)
        tool = TeamTool()
        tool.observer(observer)  # type: ignore[arg-type]  # satisfies the protocol structurally
        yield _Team(system, orchestrator, observer, tool)
    finally:
        system.shutdown(timeout=10)


def test_an_unprefixed_name_is_hired_with_at_and_is_addressable(team: _Team) -> None:
    """AC 5: the command prefixes ``@``, and the member answers at the resolved name."""
    team.hire_member("Developer", name="Braking")

    resolved = team.orchestrator.get_team_member("@Braking")
    assert resolved is not None, "no member resolves as '@Braking'"
    assert team.orchestrator.get_team_member("Braking") is None
    assert team.system.ask(resolved, PingMessage(), timeout=WAIT_S) == "@Braking"


def test_a_duplicate_name_within_one_call_hires_the_first_only(team: _Team) -> None:
    """AC 7: the reservation sees the first hire, so the second is a name refusal."""
    with pytest.raises(RetriableError) as exc_info:
        team.hire_members(
            [MemberHire(role="Developer", name="@X"), MemberHire(role="Tester", name="@X")]
        )

    message = str(exc_info.value)
    assert message.startswith("Partial success - Members hired: ['@X'].")
    assert "Hire errors - member name(s) refused: '@X' (role 'Tester'):" in message
    assert "'@X' is already taken" in message
    assert [member.role for member in team.members_named("@X")] == ["Developer"]


def _hire_in_thread(hire: Callable[[], ActorAddress], outcomes: list[object]) -> threading.Thread:
    def run() -> None:
        try:
            outcomes.append(hire())
        except Exception as error:  # noqa: BLE001 — the outcome is what is asserted
            outcomes.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_two_parallel_hires_of_one_name_hire_once(team: _Team) -> None:
    """AC 8 (free-running): two threads race on one name; exactly one wins."""
    barrier = threading.Barrier(2, timeout=WAIT_S)
    outcomes: list[object] = []

    def hire() -> ActorAddress:
        barrier.wait()
        return team.hire_member("Developer", name="@Racer")

    threads = [_hire_in_thread(hire, outcomes) for _ in range(2)]
    for thread in threads:
        thread.join(timeout=WAIT_S)
        assert not thread.is_alive(), "a hire never returned"

    refusals = [o for o in outcomes if isinstance(o, MemberNameRefusedError)]
    hires = [o for o in outcomes if isinstance(o, ActorAddress)]
    assert len(hires) == 1 and len(refusals) == 1, outcomes
    assert len(team.members_named("@Racer")) == 1


def test_the_reservation_is_held_across_create_actor(team: _Team) -> None:
    """AC 8 (deterministic): while one hire sits inside ``createActor``, the name is taken.

    The first hire is held in ``createActor`` until the second has returned. A release
    before ``createActor`` — or no reservation at all — lets the second hire through.
    """
    entered = threading.Event()
    go = threading.Event()
    first_config: list[BaseConfig] = []

    def hold_the_first(config: BaseConfig) -> None:
        if first_config:
            return  # only the first hire is held
        first_config.append(config)
        entered.set()
        assert go.wait(timeout=WAIT_S), "the test never released the first hire"

    team.observer.before_create = hold_the_first
    outcomes: list[object] = []
    first = _hire_in_thread(lambda: team.hire_member("Developer", name="@Held"), outcomes)
    try:
        assert entered.wait(timeout=WAIT_S), "the first hire never reached createActor"

        with pytest.raises(MemberNameRefusedError, match="'@Held' is already taken"):
            team.hire_member("Tester", name="@Held")
    finally:
        go.set()
        first.join(timeout=WAIT_S)

    assert not first.is_alive(), "the first hire never returned"
    assert len(outcomes) == 1 and isinstance(outcomes[0], ActorAddress), outcomes
    assert [member.role for member in team.members_named("@Held")] == ["Developer"]


def test_the_orchestrator_own_name_is_refused(team: _Team) -> None:
    """AC 9: ``Orchestrator`` becomes ``@Orchestrator``, which the reservation refuses."""
    with pytest.raises(MemberNameRefusedError, match="'@Orchestrator' is already taken"):
        team.hire_member("Developer", name="Orchestrator")

    assert team.observer.hired == []


def test_a_fired_name_can_be_hired_again_after_a_bounded_retry(team: _Team) -> None:
    """AC 10: the ``StopMessage`` lands asynchronously, so the first rehire may be refused.

    What is pinned is that a bounded retry succeeds, not that the first attempt does.
    Only a name refusal is retried: any other failure is a real one and surfaces at once.
    """
    team.hire_member("Developer", name="@Rehired")
    team.fire_member("@Rehired")

    rehired: ActorAddress | None = None
    deadline = time.monotonic() + WAIT_S
    while rehired is None and time.monotonic() < deadline:
        try:
            rehired = team.hire_member("Developer", name="@Rehired")
        except MemberNameRefusedError:
            time.sleep(0.05)

    assert rehired is not None, "the fired name was never free again"
    assert len(team.members_named("@Rehired")) == 1


def test_a_hired_description_reaches_every_roster_folded(team: _Team) -> None:
    """Story 71.2 AC 10: the description rides on the config into the real roster.

    The roster is the one the tool's provider builds: get_team() joined with the real
    orchestrator's get_member_descriptions() on agent_id. An undescribed member in the
    same team renders exactly as it always did.
    """
    described = team.hire_member(
        "Developer", name="Braking", description="  Braking system\nUrban commute  "
    )
    team.hire_member("Tester", name="Checker")

    state = team.tool.get_context_states()[0]()

    assert state is not None
    lines = state.render_full().splitlines()
    assert "@Braking (role: Developer): Braking system Urban commute" in lines
    assert "@Checker (role: Tester)" in lines
    assert team.orchestrator.get_member_descriptions() == {
        described.agent_id: "Braking system Urban commute"
    }
