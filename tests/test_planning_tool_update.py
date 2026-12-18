"""``update_planning`` refuses what it does not declare (Story 67.1, issue #461).

A tool call that carries a request list, a misspelt key, or no operation at all must
never return ``"Done"``: the agent would believe it replied or changed the plan when
nothing happened. Every payload here goes through pydantic-ai's own validator, and the
tool is taken exactly as ``ToolFactory.get_tools()`` hands it to the agent.
"""

from __future__ import annotations

import gc
import uuid
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import pytest
from akgentic.core import ActorAddressProxy
from akgentic.core.orchestrator import Orchestrator
from pydantic import ValidationError
from pydantic_ai import ModelRetry, Tool

from akgentic.tool.core import ToolFactory
from akgentic.tool.errors import RetriableError
from akgentic.tool.planning.planning import PlanningTool, UpdatePlanning
from akgentic.tool.planning.planning_actor import (
    PlanActor,
    PlanConfig,
    TaskCreate,
    UpdatePlan,
)
from akgentic.tool.team.observer import TeamManagementToolObserver
from tests.conftest import MockActorAddress

_REQUEST = {"message_type": "response", "recipient": "@X", "message": "..."}
_TASK = {"id": 1, "status": "pending", "description": "Write the summary", "owner": ""}


def _address(name: str, role: str = "Agent") -> ActorAddressProxy:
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


def _make_observer() -> Mock:
    """Weak-referenceable observer with a detached orchestrator proxy."""
    observer = Mock(spec=TeamManagementToolObserver)
    observer.orchestrator = _address("@Orchestrator", "Orchestrator")
    observer.myAddress = _address("@Manager", "Manager")
    observer.proxy_ask = Mock(return_value=Mock(spec=Orchestrator))
    return observer


def _make_plan_actor() -> PlanActor:
    """A real ``PlanActor`` with no vector store, as ``test_planning_search`` builds one."""
    actor = PlanActor()
    actor.config = PlanConfig(name="test-plan", role="ToolActor", vector_store=None)
    actor.on_start()
    return actor


def _validate(fn: Callable[..., Any], payload: dict[str, object]) -> dict[str, Any]:
    """Validate *payload* exactly as pydantic-ai does before calling the tool."""
    validated: dict[str, Any] = Tool(fn).function_schema.validator.validate_python(payload)
    return validated


class _Wired:
    """The wrapped ``update_planning`` tool with the plan proxy behind it."""

    def __init__(self, planning_proxy: object) -> None:
        self.observer = _make_observer()  # held here: the card holds it weakly
        card = PlanningTool()
        factory = ToolFactory([card], observer=self.observer, retry_exception=ModelRetry)
        card._planning_proxy = planning_proxy  # type: ignore[assignment]
        self.fn = next(t for t in factory.get_tools() if t.__name__ == "update_planning")


class TestTheEmptyCallIsRefused:
    """``UpdatePlan()`` raises a retry before the plan actor is asked."""

    def test_bare_closure_raises_retriable_error(self) -> None:
        observer = _make_observer()
        card = PlanningTool()
        card.observer(observer)
        planning_proxy = Mock()
        card._planning_proxy = planning_proxy
        update_planning = card._update_planning_factory(UpdatePlanning())

        with pytest.raises(RetriableError) as excinfo:
            update_planning(UpdatePlan())

        message = str(excinfo.value)
        for operation in ("create_tasks", "update_tasks", "delete_tasks"):
            assert operation in message
        assert "only edits the plan" in message
        assert "final answer" in message
        planning_proxy.update_planning.assert_not_called()

    def test_factory_tool_raises_the_configured_retry_exception(self) -> None:
        planning_proxy = Mock()
        wired = _Wired(planning_proxy)

        validated = _validate(wired.fn, {})
        with pytest.raises(ModelRetry, match="received no operation"):
            wired.fn(**validated)

        planning_proxy.update_planning.assert_not_called()

    def test_the_guard_runs_before_the_observer_is_dereferenced(self) -> None:
        """A pure argument check: it answers even once the agent is gone."""
        card = PlanningTool()
        card.observer(_make_observer())  # dropped at once: the card holds it weakly
        planning_proxy = Mock()
        card._planning_proxy = planning_proxy
        update_planning = card._update_planning_factory(UpdatePlanning())
        gc.collect()
        assert card._observer_or_none() is None

        with pytest.raises(RetriableError, match="received no operation"):
            update_planning(UpdatePlan())

        planning_proxy.update_planning.assert_not_called()


class TestIssue461ThroughPydanticAisValidator:
    """Request lists and misspelt keys are refused whole; the task list is unchanged."""

    def test_a_request_list_alone_is_refused(self) -> None:
        actor = _make_plan_actor()
        wired = _Wired(actor)

        with pytest.raises(ValidationError):
            _validate(wired.fn, {"messages": [_REQUEST]})

        assert actor.state.task_list == []

    def test_a_request_list_next_to_a_valid_item_is_refused_whole(self) -> None:
        actor = _make_plan_actor()
        wired = _Wired(actor)

        with pytest.raises(ValidationError):
            _validate(wired.fn, {"create_tasks": [_TASK], "messages": [_REQUEST]})

        assert actor.state.task_list == []

    def test_a_valid_call_returns_done(self) -> None:
        actor = _make_plan_actor()
        wired = _Wired(actor)

        validated = _validate(wired.fn, {"create_tasks": [_TASK]})
        assert isinstance(validated["update"], UpdatePlan)

        assert wired.fn(**validated) == "Done"
        assert [task.id for task in actor.state.task_list] == [1]
        assert actor.state.task_list[0].creator == "@Manager"

    def test_a_misspelt_status_is_refused_and_the_task_is_unchanged(self) -> None:
        actor = _make_plan_actor()
        actor.update_planning(
            UpdatePlan(create_tasks=[TaskCreate(**{**_TASK, "id": 3})]),
            MockActorAddress("@Alice", "Agent"),
        )
        before = actor.state.task_list[0].model_copy()
        wired = _Wired(actor)

        with pytest.raises(ValidationError):
            _validate(wired.fn, {"update_tasks": [{"id": 3, "state": "done"}]})

        (task,) = actor.state.task_list
        assert task == before
        assert task.status == "pending"
