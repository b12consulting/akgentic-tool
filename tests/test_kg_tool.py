"""Tests for KnowledgeGraphTool ToolCard.

Covers:
- BaseToolParam subclass defaults and channel exposure (Task 1)
- KnowledgeGraphTool config, read_only, get_graph=False (Task 2)
- Observer wiring, singleton actor proxy (Task 2)
- Factory closures: get_graph, update_graph, search (Task 2)
- Story 10-9: depends_on + vector_store field, observer no longer creates
  VectorStoreActor, vector_store propagates into KnowledgeGraphConfig.
"""

from __future__ import annotations

import typing
import uuid
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from akgentic.core.actor_address import ActorAddress
from akgentic.core.agent import AkgentType
from akgentic.core.orchestrator import Orchestrator
from pydantic import ValidationError
from pydantic_ai import ModelRetry, Tool

from akgentic.tool.core import (
    COMMAND,
    LLM_CONTEXT,
    TOOL_CALL,
    BaseToolParam,
    CommandRegistry,
    ToolFactory,
    ToolState,
    _resolve,
)
from akgentic.tool.core.event import CommandArg, ToolStateEvent
from akgentic.tool.core.observer import ActorToolObserver
from akgentic.tool.errors import RetriableError
from akgentic.tool.knowledge_graph.kg_actor import (
    KG_ACTOR_NAME,
    KG_ACTOR_ROLE,
    KnowledgeGraphActor,
    KnowledgeGraphConfig,
)
from akgentic.tool.knowledge_graph.kg_tool import (
    GetGraph,
    KnowledgeGraphTool,
    SearchGraph,
    UpdateGraph,
)
from akgentic.tool.knowledge_graph.models import (
    EntityCreate,
    GraphView,
    ManageGraph,
    RelationCreate,
    SearchQuery,
    SearchResult,
)
from akgentic.tool.vector_store.actor import VectorStoreActor
from akgentic.tool.vector_store.backends.weaviate import WEAVIATE_URL_ENV
from akgentic.tool.vector_store.hybrid import DEFAULT_ALPHA
from akgentic.tool.vector_store.protocol import (
    SEMANTIC_DISABLED,
    VectorStoreParam,
    resolve_store_param,
)

# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


class MockActorAddress(ActorAddress):
    """Mock ActorAddress for ToolCard tests."""

    def __init__(self, name: str = "test-agent", role: str = "test-role") -> None:
        self._name = name
        self._role = role
        self._agent_id = uuid.uuid4()

    @property
    def agent_id(self) -> uuid.UUID:
        return self._agent_id

    @property
    def name(self) -> str:
        return self._name

    @property
    def role(self) -> str:
        return self._role

    @property
    def team_id(self) -> uuid.UUID | None:
        return None

    @property
    def squad_id(self) -> uuid.UUID | None:
        return None

    def send(self, recipient: Any, message: Any) -> None:
        pass

    def is_alive(self) -> bool:
        return True

    def stop(self) -> None:
        pass

    @property
    def is_user_proxy(self) -> bool:
        return False

    def serialize(self) -> dict[str, Any]:
        return {"name": self._name, "role": self._role, "agent_id": str(self._agent_id)}

    def __repr__(self) -> str:
        return f"MockActorAddress(name={self._name})"


class MockActorToolObserver:
    """Mock implementing ActorToolObserver protocol for ToolCard tests."""

    def __init__(self) -> None:
        self.events: list[object] = []
        self._address = MockActorAddress("test-agent")
        self._orchestrator = MockActorAddress("orchestrator")
        self._kg_actor: KnowledgeGraphActor | None = None
        self._orchestrator_proxy = MagicMock(spec=Orchestrator)
        self._vs_addr = MockActorAddress("#VectorStore", "ToolActor")
        self._team_id = uuid.uuid4()
        self._user_id: str | None = "test-principal"
        self._state_carrier = SimpleNamespace(tool_state=ToolState())

    @property
    def myAddress(self) -> ActorAddress:  # noqa: N802
        return self._address

    @property
    def orchestrator(self) -> ActorAddress:
        return self._orchestrator

    @property
    def team_id(self) -> uuid.UUID:
        return self._team_id

    @property
    def user_id(self) -> str | None:
        return self._user_id

    @property
    def state(self) -> SimpleNamespace:
        return self._state_carrier

    def notify_event(self, event: object) -> None:
        self.events.append(event)

    def proxy_ask(
        self,
        actor: ActorAddress,
        actor_type: type[AkgentType] | None = None,
        timeout: int | None = None,
    ) -> Any:
        if actor == self._orchestrator:
            return self._orchestrator_proxy
        # Return mock VectorStoreActor proxy for VS address
        if actor == self._vs_addr:
            return MagicMock()
        # Return the real KG actor for KG actor address
        if self._kg_actor is not None:
            return self._kg_actor
        return MagicMock()

    def proxy_tell(
        self,
        actor: ActorAddress,
        actor_type: type[AkgentType] | None = None,
    ) -> Any:
        return self.proxy_ask(actor, actor_type)

    def setup_kg_actor(self) -> KnowledgeGraphActor:
        """Create a real KG actor and wire it for proxy_ask."""
        from akgentic.tool.knowledge_graph.models import KnowledgeGraphState

        actor = KnowledgeGraphActor()
        # Set typed config so search methods can access search_score_threshold.
        actor.config = KnowledgeGraphConfig(name=KG_ACTOR_NAME, role=KG_ACTOR_ROLE)
        # Manually init without orchestrator dependency
        actor.state = KnowledgeGraphState()
        actor.state.observer(actor)
        actor._vs_proxy = None
        actor._embedder = None
        actor._state_event_seq = 0
        self._kg_actor = actor
        kg_addr = MockActorAddress(KG_ACTOR_NAME, KG_ACTOR_ROLE)

        # getChildrenOrCreate returns VS addr for #VectorStore, KG addr for #KnowledgeGraphTool
        def _get_children_or_create(
            actor_class: type,
            config: object = None,
        ) -> MockActorAddress:
            from akgentic.tool.vector_store.actor import VectorStoreActor as _VSActor

            if actor_class is _VSActor:
                return self._vs_addr
            return kg_addr

        self._orchestrator_proxy.getChildrenOrCreate.side_effect = _get_children_or_create
        return actor


def test_mock_actor_tool_observer_conforms_to_protocol() -> None:
    """Story 35-1 sweep: the fake satisfies the widened ``ActorToolObserver``."""
    assert isinstance(MockActorToolObserver(), ActorToolObserver)


# ===========================================================================
# Task 1: BaseToolParam subclasses — channel exposure defaults
# ===========================================================================


class TestGetGraphParam:
    """GetGraph exposes on LLM_CONTEXT + COMMAND by default."""

    def test_default_channels(self) -> None:
        param = GetGraph()
        assert param.expose == {LLM_CONTEXT, COMMAND}

    def test_is_base_tool_param(self) -> None:
        assert issubclass(GetGraph, BaseToolParam)


class TestUpdateGraphParam:
    """UpdateGraph exposes on TOOL_CALL by default."""

    def test_default_channels(self) -> None:
        param = UpdateGraph()
        assert param.expose == {TOOL_CALL}

    def test_is_base_tool_param(self) -> None:
        assert issubclass(UpdateGraph, BaseToolParam)


class TestSearchGraphParam:
    """SearchGraph exposes on TOOL_CALL + COMMAND by default."""

    def test_default_channels(self) -> None:
        param = SearchGraph()
        assert param.expose == {TOOL_CALL, COMMAND}

    def test_is_base_tool_param(self) -> None:
        assert issubclass(SearchGraph, BaseToolParam)


class TestParamResolve:
    """_resolve() works with KG param types."""

    def test_resolve_true_returns_default_instance(self) -> None:
        result = _resolve(True, GetGraph)
        assert isinstance(result, GetGraph)
        assert result.expose == {LLM_CONTEXT, COMMAND}

    def test_resolve_false_returns_none(self) -> None:
        result = _resolve(False, GetGraph)
        assert result is None

    def test_resolve_instance_returns_same(self) -> None:
        custom = GetGraph(expose={COMMAND})
        result = _resolve(custom, GetGraph)
        assert result is custom
        assert result is not None
        assert result.expose == {COMMAND}


# ===========================================================================
# Task 2: KnowledgeGraphTool — default config, observer, factories
# ===========================================================================


class TestKnowledgeGraphToolDefaults:
    """KnowledgeGraphTool field defaults (2.1)."""

    def test_default_get_graph_is_true(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.get_graph is True

    def test_default_update_graph_is_true(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.update_graph is True

    def test_default_search_is_true(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.search is True

    def test_default_read_only_is_false(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.read_only is False


class TestKnowledgeGraphToolObserver:
    """observer() wiring — singleton actor creation (2.2, story 10-9)."""

    def test_observer_requires_orchestrator(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer._orchestrator = None  # type: ignore[assignment]
        with pytest.raises(ValueError, match="orchestrator"):
            tool.observer(observer)

    def test_observer_creates_the_store_then_the_kg_actor(self) -> None:
        """An in-memory card creates the store first, then the actor that looks it up."""
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        addr = MockActorAddress(KG_ACTOR_NAME, KG_ACTOR_ROLE)
        observer._orchestrator_proxy.getChildrenOrCreate.return_value = addr

        tool.observer(observer)

        classes = [
            call.args[0]
            for call in observer._orchestrator_proxy.getChildrenOrCreate.call_args_list
        ]
        assert classes == [VectorStoreActor, KnowledgeGraphActor]

    def test_a_cluster_card_creates_no_store_actor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cluster backend gets no actor: only KnowledgeGraphActor is created."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        tool = KnowledgeGraphTool(vector_store=VectorStoreParam(backend="weaviate"))
        observer = MockActorToolObserver()
        kg_addr = MockActorAddress(KG_ACTOR_NAME, KG_ACTOR_ROLE)
        observer._orchestrator_proxy.getChildrenOrCreate.return_value = kg_addr

        tool.observer(observer)

        classes = [
            call.args[0]
            for call in observer._orchestrator_proxy.getChildrenOrCreate.call_args_list
        ]
        assert classes == [KnowledgeGraphActor]
        assert VectorStoreActor not in classes

    def test_observer_passes_kg_config_with_the_default_param(self) -> None:
        """The card's VectorStoreParam is propagated into KnowledgeGraphConfig."""
        tool = KnowledgeGraphTool()
        captured: list[KnowledgeGraphConfig] = []

        mock_proxy = MagicMock()

        def capture(actor_cls: type, config: object = None) -> MagicMock:
            # The card creates the store actor first when its backend needs one,
            # so only the consumer's own config is captured here.
            if isinstance(config, KnowledgeGraphConfig):
                captured.append(config)
            return MagicMock()

        mock_proxy.getChildrenOrCreate.side_effect = capture
        mock_observer = MagicMock()
        mock_observer.orchestrator = MagicMock()
        mock_observer.proxy_ask.return_value = mock_proxy

        tool.observer(mock_observer)

        assert len(captured) == 1
        assert captured[0].vector_store == VectorStoreParam()

    def test_observer_propagates_a_custom_param(self) -> None:
        """A non-default VectorStoreParam flows into KnowledgeGraphConfig."""
        tool = KnowledgeGraphTool(vector_store=VectorStoreParam(tenant="kg-tenant"))
        captured: list[KnowledgeGraphConfig] = []

        mock_proxy = MagicMock()

        def capture(actor_cls: type, config: object = None) -> MagicMock:
            # The card creates the store actor first when its backend needs one,
            # so only the consumer's own config is captured here.
            if isinstance(config, KnowledgeGraphConfig):
                captured.append(config)
            return MagicMock()

        mock_proxy.getChildrenOrCreate.side_effect = capture
        mock_observer = MagicMock()
        mock_observer.orchestrator = MagicMock()
        mock_observer.proxy_ask.return_value = mock_proxy

        tool.observer(mock_observer)

        assert len(captured) == 1
        assert captured[0].vector_store.tenant == "kg-tenant"

    def test_observer_refuses_the_old_lookup_shape(self) -> None:
        """A named-actor string is a validation error; a bool is the opt-out.

        Only the *string* half of the old ``bool | str`` field stays dead: it
        addressed a ``VectorStoreActor`` by name, and that lookup no longer
        exists. The boolean half is the opt-out, and it validates.
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            KnowledgeGraphTool(vector_store="#VectorStore-RAG")  # type: ignore[arg-type]

        assert KnowledgeGraphTool(vector_store=True).vector_store is True
        assert KnowledgeGraphTool(vector_store=False).vector_store is False

    def test_a_named_string_never_reaches_a_config(self) -> None:
        tool = KnowledgeGraphTool(vector_store=VectorStoreParam())
        captured: list[KnowledgeGraphConfig] = []

        mock_proxy = MagicMock()

        def capture(actor_cls: type, config: object = None) -> MagicMock:
            # The card creates the store actor first when its backend needs one,
            # so only the consumer's own config is captured here.
            if isinstance(config, KnowledgeGraphConfig):
                captured.append(config)
            return MagicMock()

        mock_proxy.getChildrenOrCreate.side_effect = capture
        mock_observer = MagicMock()
        mock_observer.orchestrator = MagicMock()
        mock_observer.proxy_ask.return_value = mock_proxy

        tool.observer(mock_observer)

        assert len(captured) == 1
        assert isinstance(captured[0].vector_store, VectorStoreParam)


class TestKnowledgeGraphToolDependsOn:
    """Story 10-9 AC-1: depends_on declaration + vector_store field."""

    def test_depends_on_is_empty(self) -> None:
        assert KnowledgeGraphTool().depends_on == []

    def test_depends_on_not_a_pydantic_field(self) -> None:
        assert "depends_on" not in KnowledgeGraphTool.model_fields

    def test_depends_on_not_in_model_dump(self) -> None:
        dump = KnowledgeGraphTool().model_dump()
        assert "depends_on" not in dump

    def test_vector_store_field_accepts_a_param_or_a_bool(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.vector_store is True
        assert "vector_store" in KnowledgeGraphTool.model_fields
        assert (
            KnowledgeGraphTool.model_fields["vector_store"].annotation
            == VectorStoreParam | bool
        )
        assert "collection" not in KnowledgeGraphTool.model_fields

    def test_vector_store_appears_in_model_dump(self) -> None:
        """The default dumps as the bool the author would have written."""
        dump = KnowledgeGraphTool().model_dump()
        assert "vector_store" in dump
        assert dump["vector_store"] is True
        assert isinstance(
            KnowledgeGraphTool(vector_store=VectorStoreParam()).model_dump()["vector_store"],
            dict,
        )

    def test_vector_store_roundtrip(self) -> None:
        tool = KnowledgeGraphTool(vector_store=VectorStoreParam(tenant="t1"))
        reloaded = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reloaded.vector_store.tenant == "t1"


class TestKnowledgeGraphToolReadOnly:
    """read_only=True disables update_graph (2.9)."""

    def test_read_only_disables_update_in_get_tools(self) -> None:
        tool = KnowledgeGraphTool(read_only=True)
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        tool_names = [t.__name__ for t in tools]
        assert "update_graph" not in tool_names

    def test_read_only_still_exposes_search(self) -> None:
        tool = KnowledgeGraphTool(read_only=True)
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        tool_names = [t.__name__ for t in tools]
        assert "search_graph" in tool_names


class TestKnowledgeGraphToolGetGraphFalse:
    """get_graph=False removes all get_graph exposure (2.10)."""

    def test_get_graph_false_no_context_states(self) -> None:
        tool = KnowledgeGraphTool(get_graph=False)
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        assert tool.get_context_states() == []

    def test_get_graph_false_no_commands_for_get_graph(self) -> None:
        tool = KnowledgeGraphTool(get_graph=False)
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        commands = tool.get_commands()
        assert GetGraph not in commands


class TestGetContextStates:
    """get_context_states() returns the graph-summary provider (2.3, ADR-037)."""

    def test_returns_provider_when_get_graph_enabled(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        providers = tool.get_context_states()
        assert len(providers) == 1
        assert callable(providers[0])
        assert providers[0].__name__ == "knowledge_graph_summary_state"

    def test_empty_graph_state_renders_sentinel(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        state = tool.get_context_states()[0]()
        assert state is not None
        assert state.render_full() == "Knowledge graph is empty."

    def test_state_contains_compact_summary(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(
                        name="Alice",
                        entity_type="Person",
                        description="Engineer",
                        is_root=True,
                    ),
                ]
            )
        )
        tool.observer(observer)

        state = tool.get_context_states()[0]()
        assert state is not None
        result = state.render_full()
        assert "Knowledge Graph Summary:" in result
        assert "Entities: 1" in result
        assert "Entity types: Person" in result
        assert "Root entities:" in result
        assert "Alice (Person): Engineer" in result
        assert "Use the get_graph tool" in result


class TestGetTools:
    """get_tools() returns correct factories based on channel config (2.4)."""

    def test_default_config_returns_update_and_search(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        tool_names = [t.__name__ for t in tools]
        # update_graph has TOOL_CALL, search has TOOL_CALL
        assert "update_graph" in tool_names
        assert "search_graph" in tool_names

    def test_default_config_no_get_graph_in_tools(self) -> None:
        """get_graph defaults to SYSTEM_PROMPT + COMMAND, NOT TOOL_CALL."""
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        tool_names = [t.__name__ for t in tools]
        assert "get_graph" not in tool_names

    def test_get_graph_with_tool_call_channel(self) -> None:
        """When get_graph includes TOOL_CALL, it appears in get_tools()."""
        tool = KnowledgeGraphTool(get_graph=GetGraph(expose={TOOL_CALL, COMMAND}))
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        tool_names = [t.__name__ for t in tools]
        assert "get_graph" in tool_names


class TestGetCommands:
    """get_commands() returns correct command mappings (2.5)."""

    def test_default_config_has_get_graph_and_search_commands(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        commands = tool.get_commands()
        assert GetGraph in commands
        assert SearchGraph in commands

    def test_no_update_graph_command_by_default(self) -> None:
        """update_graph defaults to TOOL_CALL only, not COMMAND."""
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        commands = tool.get_commands()
        assert UpdateGraph not in commands


class TestGetGraphFactory:
    """_get_graph_factory closure behavior (2.6)."""

    def test_get_graph_returns_formatted_string(self) -> None:
        tool = KnowledgeGraphTool(get_graph=GetGraph(expose={TOOL_CALL}))
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="Alice", entity_type="Person", description="Engineer"),
                    EntityCreate(name="Bob", entity_type="Person", description="Designer"),
                ],
                create_relations=[
                    RelationCreate(from_entity="Alice", to_entity="Bob", relation_type="KNOWS"),
                ],
            )
        )
        tool.observer(observer)

        tools = tool.get_tools()
        get_graph_fn = [t for t in tools if t.__name__ == "get_graph"][0]
        result = get_graph_fn()
        assert "Alice" in result
        assert "Bob" in result
        assert "KNOWS" in result


class TestUpdateGraphFactory:
    """_update_graph_factory closure behavior (2.7)."""

    def test_update_graph_calls_actor(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        tool.observer(observer)

        tools = tool.get_tools()
        update_fn = [t for t in tools if t.__name__ == "update_graph"][0]
        result = update_fn(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="Alice", entity_type="Person", description="Engineer"),
                ]
            )
        )
        assert result == "Done"
        assert len(actor.state.knowledge_graph.entities) == 1


class TestSearchFactory:
    """_search_factory closure behavior (2.8)."""

    def test_search_returns_formatted_string(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="Alice", entity_type="Person", description="Engineer"),
                ]
            )
        )
        tool.observer(observer)

        tools = tool.get_tools()
        search_fn = [t for t in tools if t.__name__ == "search_graph"][0]
        result = search_fn(SearchQuery(query="Alice"))
        assert "Alice" in result


# ===========================================================================
# Story 1.4 — graph view formatting and prompt-flag config tests
# (the summary rendering tests moved onto KnowledgeGraphSummaryState in
# tests/test_kg_state.py — story 31-4)
# ===========================================================================


def _build_summary_view() -> GraphView:
    """Build a GraphView with varied types and root entities for summary tests."""
    from akgentic.tool.knowledge_graph.models import Entity, Relation

    entities = [
        Entity(
            name="Product",
            entity_type="Component",
            description="Main product platform",
            is_root=True,
        ),
        Entity(
            name="AuthService",
            entity_type="Service",
            description="Central authentication service",
            is_root=True,
        ),
        Entity(
            name="UserDB",
            entity_type="Database",
            description="Primary user data store",
            is_root=True,
        ),
        Entity(name="Cache", entity_type="Component", description="Redis cache layer"),
        Entity(name="Logger", entity_type="Service", description="Logging service"),
    ]
    relations = [
        Relation(
            from_entity="Product",
            to_entity="AuthService",
            relation_type="DEPENDS_ON",
        ),
        Relation(
            from_entity="AuthService",
            to_entity="UserDB",
            relation_type="STORES_IN",
        ),
        Relation(
            from_entity="Product",
            to_entity="Cache",
            relation_type="CONNECTS_TO",
        ),
    ]
    return GraphView(entities=entities, relations=relations)


class TestFormatGraphView:
    """Story 1.4 Task 4.4: _format_graph_view static method."""

    def test_format_graph_view_still_returns_full_details(self) -> None:
        """Task 4.4: _format_graph_view unchanged — still returns full entity/relation details."""
        view = _build_summary_view()
        result = KnowledgeGraphTool._format_graph_view(view)
        assert "Knowledge Graph:" in result
        assert "Entities:" in result
        assert "Relations:" in result
        # Full details — every entity listed
        assert "Product" in result
        assert "Cache" in result
        assert "Logger" in result


class TestSummaryStateConfig:
    """Story 1.4 Task 4.3/4.5: prompt flags passed through to the summary state."""

    def test_prompt_schema_disabled(self) -> None:
        tool = KnowledgeGraphTool(get_graph=GetGraph(prompt_include_schema=False))
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="X", entity_type="T", description="d", is_root=True),
                ]
            )
        )
        tool.observer(observer)

        state = tool.get_context_states()[0]()
        assert state is not None
        result = state.render_full()
        assert "Entity types:" not in result
        assert "Entities: 1" in result

    def test_prompt_roots_disabled(self) -> None:
        tool = KnowledgeGraphTool(get_graph=GetGraph(prompt_include_roots=False))
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="X", entity_type="T", description="d", is_root=True),
                ]
            )
        )
        tool.observer(observer)

        state = tool.get_context_states()[0]()
        assert state is not None
        result = state.render_full()
        assert "Root entities:" not in result
        assert "Entity types:" in result


# ===========================================================================
# Story 10-10 — KnowledgeGraphTool.vector_store field + observer propagation
# ===========================================================================


class TestKnowledgeGraphToolCollectionField:
    """AC-1: KnowledgeGraphTool.vector_store is a VectorStoreParam field."""

    def test_the_default_resolves_to_a_default_param(self) -> None:
        """The default is ``True``, and ``True`` resolves to ``VectorStoreParam()``.

        The card records the author's declaration; the settings live one step
        later, in what the normaliser produces from it.
        """
        tool = KnowledgeGraphTool()
        assert tool.vector_store is True

        param = resolve_store_param(tool.vector_store)
        assert param == VectorStoreParam()
        # Default values explicitly (guards against AC-11 regressions).
        assert param is not None
        assert param.dimension == 1536
        assert param.backend == "inmemory"
        assert param.tenant is None

    def test_collection_field_present_in_model_fields(self) -> None:
        assert "vector_store" in KnowledgeGraphTool.model_fields

    def test_collection_appears_in_model_dump(self) -> None:
        dump = KnowledgeGraphTool().model_dump()
        assert "vector_store" in dump

    def test_custom_collection_stored_on_instance(self) -> None:
        custom = VectorStoreParam(backend="weaviate", tenant="team-42")
        tool = KnowledgeGraphTool(vector_store=custom)
        assert tool.vector_store is custom
        assert tool.vector_store.backend == "weaviate"
        assert tool.vector_store.tenant == "team-42"

    def test_collection_roundtrip_default(self) -> None:
        tool = KnowledgeGraphTool()
        reloaded = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reloaded.vector_store is True
        assert resolve_store_param(reloaded.vector_store) == VectorStoreParam()

    def test_collection_roundtrip_custom(self) -> None:
        tool = KnowledgeGraphTool(
            vector_store=VectorStoreParam(backend="weaviate", tenant="team-123")
        )
        reloaded = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reloaded.vector_store.backend == "weaviate"
        assert reloaded.vector_store.tenant == "team-123"
        # Non-touched fields preserved at VectorStoreParam defaults.
        assert reloaded.vector_store.dimension == 1536

    def test_independent_tools_do_not_share_a_mutable_param(self) -> None:
        """Two default cards can never mutate one another's store settings.

        The default is now the immutable ``True`` rather than a shared object, so
        the aliasing this spec guards against moved one step later: it is
        ``resolve_store_param`` that must hand each caller its own param.
        """
        a = KnowledgeGraphTool()
        b = KnowledgeGraphTool()
        assert a.vector_store is True
        assert b.vector_store is True
        assert resolve_store_param(a.vector_store) is not resolve_store_param(b.vector_store)


class TestKnowledgeGraphToolObserverCollection:
    """AC-4: observer() propagates the exact ``collection`` into ``KnowledgeGraphConfig``."""

    def _run_observer(self, tool: KnowledgeGraphTool) -> list[KnowledgeGraphConfig]:
        captured: list[KnowledgeGraphConfig] = []
        mock_proxy = MagicMock()

        def capture(actor_cls: type, config: object = None) -> MagicMock:
            # The card creates the store actor first when its backend needs one,
            # so only the consumer's own config is captured here.
            if isinstance(config, KnowledgeGraphConfig):
                captured.append(config)
            return MagicMock()

        mock_proxy.getChildrenOrCreate.side_effect = capture
        mock_observer = MagicMock()
        mock_observer.orchestrator = MagicMock()
        mock_observer.proxy_ask.return_value = mock_proxy
        tool.observer(mock_observer)
        return captured

    def test_observer_propagates_custom_collection_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exact VectorStoreParam object on the ToolCard reaches the config."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        custom = VectorStoreParam(backend="weaviate", tenant="t1")
        tool = KnowledgeGraphTool(vector_store=custom)

        captured = self._run_observer(tool)

        assert len(captured) == 1
        # Identity match — same object, no copy/reconstruction.
        assert captured[0].vector_store is custom

    def test_observer_propagates_default_collection_structurally_equal(self) -> None:
        """Default ``KnowledgeGraphTool()`` propagates a VectorStoreParam() to the config.

        Verifies the AC-11 backward-compatibility guarantee: the value reaching
        ``_acquire_vs_proxy`` via ``self.config.vector_store`` is structurally
        identical to the historical hardcoded ``VectorStoreParam()``.
        """
        tool = KnowledgeGraphTool()  # default collection

        captured = self._run_observer(tool)

        assert len(captured) == 1
        assert captured[0].vector_store == VectorStoreParam()

    def test_observer_does_not_mutate_tool_collection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """observer() passes collection through without mutating the ToolCard."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        custom = VectorStoreParam(backend="weaviate", tenant="zz")
        tool = KnowledgeGraphTool(vector_store=custom)
        before_dump = tool.vector_store.model_dump()

        self._run_observer(tool)

        assert tool.vector_store.model_dump() == before_dump


# ---------------------------------------------------------------------------
# Story 10-11 — conditional depends_on property
# ---------------------------------------------------------------------------


class TestKnowledgeGraphToolDeclaresNoDependency:
    """The card owns its store, so it names no prerequisite card."""

    def test_depends_on_is_the_base_property(self) -> None:
        from akgentic.tool.core import ToolCard

        assert KnowledgeGraphTool.depends_on is ToolCard.depends_on
        assert KnowledgeGraphTool().depends_on == []

    def test_depends_on_is_empty_whatever_the_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        for backend in ("inmemory", "weaviate"):
            card = KnowledgeGraphTool(vector_store=VectorStoreParam(backend=backend))
            assert card.depends_on == []

    def test_depends_on_not_in_model_fields(self) -> None:
        """depends_on is a @property, not a Pydantic field."""
        assert "depends_on" not in KnowledgeGraphTool.model_fields

    def test_depends_on_not_in_model_dump(self) -> None:
        """depends_on never appears in serialised output."""
        tool = KnowledgeGraphTool()
        assert "depends_on" not in tool.model_dump()
        assert "depends_on" not in tool.model_dump(mode="json")

    def test_round_trip_preserves_the_param_and_the_empty_edge(self) -> None:
        tool = KnowledgeGraphTool(vector_store=VectorStoreParam(tenant="kg-tenant"))
        reconstructed = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reconstructed.depends_on == []
        assert reconstructed.vector_store.tenant == "kg-tenant"


# ===========================================================================
# Story 10-13 — search_top_k, search_score_threshold fields + propagation
# ===========================================================================


class TestKnowledgeGraphToolSearchFields:
    """AC-1: KnowledgeGraphTool has search_top_k and search_score_threshold fields."""

    def test_default_search_top_k(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.search_top_k == 10

    def test_default_search_score_threshold(self) -> None:
        tool = KnowledgeGraphTool()
        assert tool.search_score_threshold == 0.3

    def test_search_top_k_field_in_model_fields(self) -> None:
        assert "search_top_k" in KnowledgeGraphTool.model_fields

    def test_search_score_threshold_field_in_model_fields(self) -> None:
        assert "search_score_threshold" in KnowledgeGraphTool.model_fields

    def test_custom_search_top_k(self) -> None:
        tool = KnowledgeGraphTool(search_top_k=15)
        assert tool.search_top_k == 15

    def test_custom_search_score_threshold(self) -> None:
        tool = KnowledgeGraphTool(search_score_threshold=0.4)
        assert tool.search_score_threshold == 0.4

    def test_roundtrip_with_defaults(self) -> None:
        """AC-6: default values round-trip cleanly."""
        tool = KnowledgeGraphTool()
        reloaded = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reloaded.search_top_k == 10
        assert reloaded.search_score_threshold == 0.3

    def test_roundtrip_with_custom_values(self) -> None:
        """AC-5: catalog YAML config values round-trip cleanly."""
        tool = KnowledgeGraphTool(search_top_k=15, search_score_threshold=0.4)
        reloaded = KnowledgeGraphTool.model_validate(tool.model_dump())
        assert reloaded.search_top_k == 15
        assert reloaded.search_score_threshold == 0.4

    def test_appears_in_model_dump(self) -> None:
        dump = KnowledgeGraphTool().model_dump()
        assert "search_top_k" in dump
        assert "search_score_threshold" in dump
        assert dump["search_top_k"] == 10
        assert dump["search_score_threshold"] == 0.3


class TestKnowledgeGraphToolObserverSearchFields:
    """AC-2: observer() propagates search_top_k and search_score_threshold."""

    def _run_observer(
        self,
        tool: KnowledgeGraphTool,
    ) -> list[KnowledgeGraphConfig]:
        from unittest.mock import MagicMock

        captured: list[KnowledgeGraphConfig] = []
        mock_proxy = MagicMock()

        def capture(actor_cls: type, config: object = None) -> MagicMock:
            # The card creates the store actor first when its backend needs one,
            # so only the consumer's own config is captured here.
            if isinstance(config, KnowledgeGraphConfig):
                captured.append(config)
            return MagicMock()

        mock_proxy.getChildrenOrCreate.side_effect = capture
        mock_observer = MagicMock()
        mock_observer.orchestrator = MagicMock()
        mock_observer.proxy_ask.return_value = mock_proxy
        tool.observer(mock_observer)
        return captured

    def test_observer_propagates_default_search_fields(self) -> None:
        tool = KnowledgeGraphTool()
        captured = self._run_observer(tool)
        assert len(captured) == 1
        assert captured[0].search_top_k == 10
        assert captured[0].search_score_threshold == 0.3

    def test_observer_propagates_custom_search_fields(self) -> None:
        tool = KnowledgeGraphTool(search_top_k=15, search_score_threshold=0.4)
        captured = self._run_observer(tool)
        assert len(captured) == 1
        assert captured[0].search_top_k == 15
        assert captured[0].search_score_threshold == 0.4

    def test_observer_propagates_default_hybrid_alpha(self) -> None:
        captured = self._run_observer(KnowledgeGraphTool())
        assert captured[0].hybrid_alpha == DEFAULT_ALPHA

    def test_observer_propagates_custom_hybrid_alpha(self) -> None:
        """Without this the knob is unreachable from a catalog YAML."""
        captured = self._run_observer(KnowledgeGraphTool(hybrid_alpha=0.2))
        assert captured[0].hybrid_alpha == 0.2


class TestTheSearchClosureAnswersADeclinedStore:
    """``mode="vector"`` on a store-less card answers a sentence, not nothing.

    The sentence lives on the card rather than in the actor because
    ``KnowledgeGraphActor.search`` returns a ``SearchResult``, which has no
    channel for one, and ``_format_search_result`` renders an empty result as
    "No results found." — an assertion about the graph rather than about the
    configuration.

    Every negative below is paired: the disabled card's closure is checked
    against an enabled card's closure over the same double, so "it did not ask
    the actor" cannot pass by the closure never being reachable.
    """

    @staticmethod
    def _search_callable(tool: KnowledgeGraphTool) -> tuple[Any, MagicMock]:
        """Wire *tool* to a recording actor proxy and return its search closure."""
        from akgentic.tool.knowledge_graph.models import SearchResult

        proxy = MagicMock()
        proxy.search.return_value = SearchResult(hits=[])

        observer = MockActorToolObserver()
        observer._kg_actor = proxy  # type: ignore[assignment]
        tool.observer(observer)

        search_fn = next(t for t in tool.get_tools() if t.__name__ == "search_graph")
        return search_fn, proxy

    def test_a_disabled_card_answers_the_sentence_without_asking_the_actor(self) -> None:
        from akgentic.tool.vector_store.protocol import SEMANTIC_DISABLED

        search_fn, proxy = self._search_callable(KnowledgeGraphTool(vector_store=False))

        assert search_fn(SearchQuery(query="Alice", mode="vector")) == SEMANTIC_DISABLED
        assert proxy.search.call_count == 0

    def test_an_enabled_card_asks_the_actor_for_the_same_query(self) -> None:
        """The positive half: the closure is reachable and does ask."""
        from akgentic.tool.vector_store.protocol import SEMANTIC_DISABLED

        search_fn, proxy = self._search_callable(KnowledgeGraphTool(vector_store=True))

        result = search_fn(SearchQuery(query="Alice", mode="vector"))
        assert proxy.search.call_count == 1
        assert result != SEMANTIC_DISABLED

    @pytest.mark.parametrize("mode", ["keyword", "hybrid"])
    def test_a_disabled_card_still_asks_the_actor_for_the_other_two_modes(
        self, mode: str
    ) -> None:
        """Only ``mode="vector"`` is short-circuited; the tool is not unregistered."""
        from akgentic.tool.vector_store.protocol import SEMANTIC_DISABLED

        search_fn, proxy = self._search_callable(KnowledgeGraphTool(vector_store=False))

        result = search_fn(SearchQuery(query="Alice", mode=mode))
        assert proxy.search.call_count == 1
        assert result != SEMANTIC_DISABLED

    def test_the_capability_stays_registered_when_disabled(self) -> None:
        """Keyword and hybrid are fully functional, so nothing is unregistered."""
        tool = KnowledgeGraphTool(vector_store=False)
        observer = MockActorToolObserver()
        observer.setup_kg_actor()
        tool.observer(observer)

        assert "search_graph" in [t.__name__ for t in tool.get_tools()]


class TestTheSearchGraphCommandTakesText:
    """``/search_graph <free text>`` searches the graph — always through the registry.

    Every command spec here goes through ``registry.dispatch(...)``. A call to the closure
    from ``get_commands()`` bypasses tokenising and coercion, and that is exactly
    the shape that let a model-typed command ship: the closure accepted a
    ``SearchQuery`` while no human could type one.
    """

    @staticmethod
    def _wire(tool: KnowledgeGraphTool) -> MagicMock:
        """Wire *tool* to a recording actor proxy and return the proxy."""
        proxy = MagicMock()
        proxy.search.return_value = SearchResult(hits=[])

        observer = MockActorToolObserver()
        observer._kg_actor = proxy  # type: ignore[assignment]
        tool.observer(observer)
        return proxy

    @classmethod
    def _registry(cls, tool: KnowledgeGraphTool) -> tuple[CommandRegistry, MagicMock]:
        """Wire *tool* to a recording actor proxy and build its command registry."""
        proxy = cls._wire(tool)
        return ToolFactory(tool_cards=[tool]).get_command_registry(), proxy

    def test_the_command_takes_options_then_a_free_text_query(self) -> None:
        registry, _ = self._registry(KnowledgeGraphTool())

        descriptor = next(d for d in registry.descriptors() if d.name == "search_graph")
        assert [
            (a.name, a.type, a.keyword_only, a.rest_of_line, a.required, a.choices)
            for a in descriptor.args
        ] == [
            ("mode", "string", True, False, False, ["hybrid", "vector", "keyword"]),
            ("top_k", "string", True, False, False, None),
            ("include_neighbors", "boolean", True, False, False, ["true", "false"]),
            ("include_edges", "boolean", True, False, False, ["true", "false"]),
            ("find_paths", "boolean", True, False, False, ["true", "false"]),
            ("score_threshold", "string", True, False, False, None),
            ("query", "string", False, True, True, None),
        ]
        assert all(isinstance(a, CommandArg) and a.description for a in descriptor.args)
        assert descriptor.tool_card == "KnowledgeGraphTool"
        assert "/search_graph " in descriptor.description

    def test_the_free_text_reaches_the_actor_as_the_query(self) -> None:
        registry, proxy = self._registry(KnowledgeGraphTool())

        result = registry.dispatch("/search_graph mailing list")

        assert result == "No results found."
        proxy.search.assert_called_once()
        (query,) = proxy.search.call_args.args
        assert isinstance(query, SearchQuery)
        assert query.query == "mailing list"
        assert query.mode == "hybrid"
        # ``None`` lets the actor apply the card's own defaults.
        assert query.top_k is None
        assert query.score_threshold is None
        assert (query.include_neighbors, query.include_edges, query.find_paths) == (
            False,
            False,
            False,
        )

    def _query(self, text: str) -> SearchQuery:
        """Dispatch *text* and return the ``SearchQuery`` the actor received."""
        registry, proxy = self._registry(KnowledgeGraphTool())
        registry.dispatch(text)
        (query,) = proxy.search.call_args.args
        return query

    def test_a_plain_first_word_is_the_query_not_the_mode(self) -> None:
        query = self._query("/search_graph mailing list")
        assert (query.query, query.mode) == ("mailing list", "hybrid")

    def test_the_options_reach_the_actor(self) -> None:
        query = self._query("/search_graph top_k=3 include_edges=true find_paths=1 foo")
        assert (query.top_k, query.include_edges, query.find_paths) == (3, True, True)
        assert (query.include_neighbors, query.query) == (False, "foo")

    def test_a_quoted_first_word_of_the_text_is_kept_verbatim(self) -> None:
        query = self._query('/search_graph mode=keyword "exact" phrase')
        assert (query.query, query.mode) == ('"exact" phrase', "keyword")

    def test_option_like_text_after_the_first_word_is_text(self) -> None:
        query = self._query("/search_graph mailing mode=vector")
        assert (query.query, query.mode) == ("mailing mode=vector", "hybrid")

    def test_a_broken_quote_is_the_query(self) -> None:
        assert self._query('/search_graph "mailing list').query == '"mailing list'

    def test_a_bad_mode_is_the_commands_failure_and_the_actor_is_not_asked(self) -> None:
        registry, proxy = self._registry(KnowledgeGraphTool())

        result = registry.dispatch("/search_graph mode=x mailing")

        assert result is not None
        assert result.startswith("Command 'search_graph' failed:")
        assert proxy.search.call_count == 0

    def test_vector_mode_on_a_store_less_card_is_the_sentence(self) -> None:
        registry, proxy = self._registry(KnowledgeGraphTool(vector_store=False))

        assert registry.dispatch("/search_graph mode=vector Alice") == SEMANTIC_DISABLED
        assert proxy.search.call_count == 0

    def test_the_hits_are_rendered_for_a_human(self) -> None:
        tool = KnowledgeGraphTool()
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        actor.update_graph(
            ManageGraph(
                create_entities=[
                    EntityCreate(name="Alice", entity_type="Person", description="Engineer"),
                ]
            )
        )
        tool.observer(observer)
        registry = ToolFactory(tool_cards=[tool]).get_command_registry()

        result = registry.dispatch("/search_graph Alice")

        assert result is not None
        assert result.startswith("Search Results:")
        assert "Alice" in result

    def test_an_empty_query_is_a_usage_result_not_a_fallback(self) -> None:
        registry, proxy = self._registry(KnowledgeGraphTool())

        result = registry.dispatch("/search_graph")

        assert result is not None
        assert "missing required argument" in result
        assert "query" in result
        assert proxy.search.call_count == 0

    def test_a_store_less_card_still_serves_the_command_hybrid_results(self) -> None:
        """The command answers exactly what the tool closure answers for hybrid."""
        tool = KnowledgeGraphTool(vector_store=False)
        registry, proxy = self._registry(tool)
        search_tool = next(t for t in tool.get_tools() if t.__name__ == "search_graph")

        from_command = registry.dispatch("/search_graph Alice")
        from_tool = search_tool(SearchQuery(query="Alice", mode="hybrid"))

        assert from_command != SEMANTIC_DISABLED
        assert from_command == from_tool
        assert proxy.search.call_count == 2
        assert proxy.search.call_args_list[0] == proxy.search.call_args_list[1]

    def test_both_channels_run_one_guarded_searcher(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both closures route through ``_graph_searcher`` — neither re-implements it."""
        seen: list[SearchQuery] = []

        def recording_searcher(self: KnowledgeGraphTool) -> Callable[[SearchQuery], str]:
            def search(query: SearchQuery) -> str:
                seen.append(query)
                return "recorded"

            return search

        monkeypatch.setattr(KnowledgeGraphTool, "_graph_searcher", recording_searcher)
        tool = KnowledgeGraphTool()
        registry, proxy = self._registry(tool)
        search_tool = next(t for t in tool.get_tools() if t.__name__ == "search_graph")

        assert registry.dispatch("/search_graph mailing list") == "recorded"
        assert search_tool(SearchQuery(query="Alice", mode="vector")) == "recorded"
        assert [q.query for q in seen] == ["mailing list", "Alice"]
        assert proxy.search.call_count == 0

    def test_the_guarded_searcher_answers_vector_mode_on_a_store_less_card(self) -> None:
        """The semantic-disabled verdict is answered before the actor is asked."""
        tool = KnowledgeGraphTool(vector_store=False)
        proxy = self._wire(tool)

        search = tool._graph_searcher()

        assert search(SearchQuery(query="Alice", mode="vector")) == SEMANTIC_DISABLED
        assert proxy.search.call_count == 0
        assert search(SearchQuery(query="Alice", mode="hybrid")) == "No results found."
        assert proxy.search.call_count == 1

    def test_the_tool_keeps_its_structured_signature(self) -> None:
        """The LLM keeps ``SearchQuery``; only the command takes text."""
        tool = KnowledgeGraphTool(search=SearchGraph(instructions="Prefer hybrid."))
        self._wire(tool)

        search_tool = next(t for t in tool.get_tools() if t.__name__ == "search_graph")

        hints = typing.get_type_hints(search_tool)
        assert hints == {"query": SearchQuery, "return": str}
        assert "Prefer hybrid." in (search_tool.__doc__ or "")


# ---------------------------------------------------------------------------
# Story 67.1 (issue #461): update_graph refuses what it does not declare
# ---------------------------------------------------------------------------

_REQUEST = {"message_type": "response", "recipient": "@X", "message": "..."}
_ENTITY = {"name": "Alice", "entity_type": "Person", "description": "Engineer"}


class TestUpdateGraphRefusesWhatItDoesNotDeclare:
    """A request list, an undeclared key or an empty call never returns ``"Done"``."""

    def _wire(self) -> tuple[Callable[..., Any], KnowledgeGraphActor, list[object]]:
        """Return the wrapped ``update_graph`` the agent receives, its actor and its events."""
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        captured: list[object] = []
        actor.notify_event = MagicMock(side_effect=captured.append)  # type: ignore[method-assign]
        factory = ToolFactory([KnowledgeGraphTool()], observer=observer, retry_exception=ModelRetry)
        update_fn = next(t for t in factory.get_tools() if t.__name__ == "update_graph")
        self._observer = observer  # the card holds its observer weakly
        return update_fn, actor, captured

    @staticmethod
    def _validate(fn: Callable[..., Any], payload: dict[str, object]) -> dict[str, Any]:
        """Validate *payload* exactly as pydantic-ai does before calling the tool."""
        validated: dict[str, Any] = Tool(fn).function_schema.validator.validate_python(payload)
        return validated

    def test_the_empty_call_raises_retriable_error_when_called_bare(self) -> None:
        observer = MockActorToolObserver()
        actor = observer.setup_kg_actor()
        tool = KnowledgeGraphTool()
        tool.observer(observer)
        update_fn = next(t for t in tool.get_tools() if t.__name__ == "update_graph")
        actor.update_graph = MagicMock()  # type: ignore[method-assign]

        with pytest.raises(RetriableError) as excinfo:
            update_fn(ManageGraph())

        message = str(excinfo.value)
        for operation in (
            "create_entities",
            "update_entities",
            "delete_entities",
            "create_relations",
            "delete_relations",
        ):
            assert operation in message
        assert "final answer" in message
        actor.update_graph.assert_not_called()

    def test_the_empty_call_raises_the_configured_retry_exception(self) -> None:
        update_fn, actor, captured = self._wire()
        spy = MagicMock(wraps=actor.update_graph)
        actor.update_graph = spy  # type: ignore[method-assign]

        validated = self._validate(update_fn, {})
        with pytest.raises(ModelRetry, match="received no operation"):
            update_fn(**validated)

        spy.assert_not_called()
        assert captured == []

    def test_a_request_list_alone_is_refused(self) -> None:
        update_fn, actor, captured = self._wire()

        with pytest.raises(ValidationError):
            self._validate(update_fn, {"messages": [_REQUEST]})

        assert actor.state.knowledge_graph.entities == []
        assert captured == []

    def test_a_request_list_next_to_a_valid_item_is_refused_whole(self) -> None:
        update_fn, actor, captured = self._wire()

        with pytest.raises(ValidationError):
            self._validate(update_fn, {"create_entities": [_ENTITY], "messages": [_REQUEST]})

        assert actor.state.knowledge_graph.entities == []
        assert captured == []

    def test_a_valid_payload_returns_done_and_emits_one_event(self) -> None:
        update_fn, actor, captured = self._wire()

        validated = self._validate(update_fn, {"create_entities": [_ENTITY]})
        assert isinstance(validated["update"], ManageGraph)

        assert update_fn(**validated) == "Done"
        assert [e.name for e in actor.state.knowledge_graph.entities] == ["Alice"]
        assert len(captured) == 1
        assert isinstance(captured[0], ToolStateEvent)
