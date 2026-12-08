"""KnowledgeGraph ToolCard integration.

Provides ``KnowledgeGraphTool`` — a ``ToolCard`` that exposes graph
operations (get_graph, update_graph, search) through configurable channels,
with read-only mode support.

Follows the same pattern as ``PlanningTool`` in akgentic.tool.planning.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field, field_validator

from akgentic.core.orchestrator import Orchestrator

# ``RestOfLine`` is a runtime import, not a ``TYPE_CHECKING`` one: the command
# registry resolves the ``/search_graph`` closure's annotations with
# ``get_type_hints`` against this module's globals, and reads ``RestOfLine`` there.
from akgentic.tool.core import (
    COMMAND,
    LLM_CONTEXT,
    TOOL_CALL,
    BaseToolParam,
    Channels,
    ContextState,
    RestOfLine,
    ToolCard,
    _resolve,
    normalize_system_prompt_to_llm_context,
)
from akgentic.tool.core.observer import ActorToolObserver
from akgentic.tool.errors import RetriableError
from akgentic.tool.knowledge_graph.kg_actor import (
    KG_ACTOR_NAME,
    KG_ACTOR_ROLE,
    KnowledgeGraphActor,
    KnowledgeGraphConfig,
)
from akgentic.tool.knowledge_graph.models import (
    GetGraphQuery,
    GraphView,
    ManageGraph,
    SearchQuery,
    SearchResult,
)
from akgentic.tool.knowledge_graph.state import KnowledgeGraphSummaryState, RootRow
from akgentic.tool.vector_store.actor import ensure_store_actor
from akgentic.tool.vector_store.hybrid import DEFAULT_ALPHA
from akgentic.tool.vector_store.protocol import (
    SEMANTIC_DISABLED,
    VectorStoreParam,
    require_backend_configured,
    require_dimension_matches,
    resolve_store_param,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# BaseToolParam subclasses (Task 1)
# ---------------------------------------------------------------------------


class GetGraph(BaseToolParam):
    """Get the full knowledge graph — as structured context state and/or command."""

    expose: set[Channels] = {LLM_CONTEXT, COMMAND}
    prompt_include_schema: bool = Field(
        default=True,
        description="Include entity/relation type schema in the graph summary context state.",
    )
    prompt_include_roots: bool = Field(
        default=True,
        description="Include root entities listing in the graph summary context state.",
    )

    _normalize_expose = field_validator("expose", mode="after")(
        normalize_system_prompt_to_llm_context
    )


class UpdateGraph(BaseToolParam):
    """Update the knowledge graph (create/update/delete entities & relations)."""

    expose: set[Channels] = {TOOL_CALL}


class SearchGraph(BaseToolParam):
    """Search the knowledge graph by keyword, vector, or hybrid mode."""

    expose: set[Channels] = {TOOL_CALL, COMMAND}


def _build_kg_summary_state(
    view: GraphView, include_schema: bool, include_roots: bool
) -> KnowledgeGraphSummaryState:
    """Snapshot the compact graph summary from a ``GraphView`` (ADR-037 §5).

    Carries the full type/root data regardless of the flags — the flags only
    gate rendering. Output scales as O(types + roots), never O(entities).

    Args:
        view: The graph view to summarize.
        include_schema: Resolved ``GetGraph.prompt_include_schema`` flag.
        include_roots: Resolved ``GetGraph.prompt_include_roots`` flag.

    Returns:
        The summary state; an empty graph is a real state whose
        ``render_full()`` is the sentinel line.
    """
    root_entities = sorted((e for e in view.entities if e.is_root), key=lambda e: e.name)
    return KnowledgeGraphSummaryState(
        entity_count=len(view.entities),
        relation_count=len(view.relations),
        entity_types=sorted({e.entity_type for e in view.entities}),
        relation_types=sorted({r.relation_type for r in view.relations}),
        roots=[
            RootRow(name=e.name, entity_type=e.entity_type, description=e.description)
            for e in root_entities
        ],
        include_schema=include_schema,
        include_roots=include_roots,
    )


# ---------------------------------------------------------------------------
# KnowledgeGraphTool ToolCard (Task 2)
# ---------------------------------------------------------------------------


class KnowledgeGraphTool(ToolCard):
    """Knowledge graph tool exposing graph operations through configurable channels.

    Follows the same actor-based pattern as ``PlanningTool``: a singleton
    ``KnowledgeGraphActor`` is created/retrieved via the orchestrator, and tool
    factories delegate to the actor proxy.

    **This card configures its own storage, or declines it**, exactly as
    ``PlanningTool`` does. ``vector_store`` says where the graph's vectors live;
    an in-memory backend gets a store actor created here, before the
    ``KnowledgeGraphActor`` that looks it up, and a cluster backend gets none.

    ``vector_store=False`` declines a store outright. Entity and relation CRUD is
    untouched and ``search`` still serves ``mode="keyword"`` and ``mode="hybrid"``
    from the graph itself; only ``mode="vector"`` has nothing to score, and it
    answers a sentence saying so rather than an empty result a reader would take
    for a fact about the graph.
    """

    vector_store: VectorStoreParam | bool = Field(
        default=True,
        description=(
            "Where the knowledge graph collection's vectors live, in one of three "
            "shapes. True (the default) means an enabled store with default settings. "
            "False means no store at all: no store actor, no embedding, and semantic "
            "search absent — keyword and hybrid search still work. A VectorStoreParam "
            "means an enabled store configured explicitly (backend, dimension, tenant, "
            "embedding model and provider). The resolved value is propagated to "
            "KnowledgeGraphConfig, which is what KnowledgeGraphActor resolves its "
            "storage engine from."
        ),
    )

    search_top_k: int = Field(
        default=10,
        description=(
            "Default maximum number of search hits to return. "
            "Can be overridden per-call via SearchQuery.top_k."
        ),
    )
    search_score_threshold: float = Field(
        default=0.3,
        description=(
            "Default minimum cosine similarity score for vector/hybrid search results. "
            "Hits below this threshold are filtered out. "
            "Can be overridden per-call via SearchQuery.score_threshold."
        ),
    )
    hybrid_alpha: float = Field(
        default=DEFAULT_ALPHA,
        ge=0.0,
        le=1.0,
        description=(
            "Weight of the vector leg when fusing hybrid search results; the keyword leg "
            "gets 1 - alpha. Matches Weaviate's hybrid() alpha parameter. Below 0.5 a "
            "keyword match outranks a strong semantic hit."
        ),
    )

    get_graph: GetGraph | bool = Field(
        default=True,
        description=(
            "Get the full graph — exposed as structured context state and command by default"
        ),
    )
    update_graph: UpdateGraph | bool = Field(
        default=True,
        description="Update graph — TOOL_CALL by default",
    )
    search: SearchGraph | bool = Field(
        default=True,
        description="Search graph — TOOL_CALL + COMMAND by default",
    )

    read_only: bool = False

    # ------------------------------------------------------------------
    # Observer / actor wiring (2.2)
    # ------------------------------------------------------------------

    def observer(self, observer: ActorToolObserver) -> None:  # type: ignore[override]
        """Attach observer, ensure the store exists, and set up the KG actor proxy.

        **The ordering that ``depends_on`` used to enforce between two cards is
        now two lines in one method.** ``ensure_store_actor`` runs before
        ``getChildrenOrCreate(KnowledgeGraphActor, …)``, because that actor
        resolves its store during its own ``on_start``; and it creates nothing
        when the param names a cluster backend.

        **A card that declined a store owes none of the three store obligations.**
        The param is resolved once, first, so a card that names an unprovisioned
        cluster and is *then* switched off does not fail its whole team's build
        for a cluster nothing will ever open.

        ``_check_kg_dependencies()`` stays unconditional and outside that guard on
        purpose. It is ``_check_vector_search_dependencies`` under an alias, so it
        guards the ``[vector_search]`` extra for the whole knowledge-graph package
        rather than for the store; whether a store-less graph should still require
        it is a question about that extra's documented contract, recorded as an
        open item on ADR-049 rather than answered here.

        Raises:
            ValueError: If observer.orchestrator is None, or — for a card that
                declared a store — if the named backend is unknown or
                unprovisioned, or the declared dimension contradicts the
                embedding model.
        """
        from akgentic.tool.knowledge_graph import _check_kg_dependencies

        _check_kg_dependencies()
        param = resolve_store_param(self.vector_store)
        if param is not None:
            require_backend_configured(param, "KnowledgeGraphTool")
            require_dimension_matches(param, "KnowledgeGraphTool")
        super().observer(observer)  # store the observer weakly via the base setter

        if observer.orchestrator is None:
            raise ValueError("KnowledgeGraphTool requires access to the orchestrator.")

        orchestrator_proxy = observer.proxy_ask(observer.orchestrator, Orchestrator)

        if param is not None:
            ensure_store_actor(param, orchestrator_proxy)
        kg_addr = orchestrator_proxy.getChildrenOrCreate(
            KnowledgeGraphActor,
            config=KnowledgeGraphConfig(
                name=KG_ACTOR_NAME,
                role=KG_ACTOR_ROLE,
                vector_store=param,
                search_top_k=self.search_top_k,
                search_score_threshold=self.search_score_threshold,
                hybrid_alpha=self.hybrid_alpha,
            ),
        )

        self._kg_proxy = observer.proxy_ask(kg_addr, KnowledgeGraphActor)

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_graph_view(view: GraphView) -> str:
        """Format a ``GraphView`` as a human-readable string."""
        if not view.entities:
            return "Knowledge graph is empty."
        lines = ["Knowledge Graph:"]
        lines.append("Entities:")
        for e in view.entities:
            lines.append(f"  - {e.name} ({e.entity_type}): {e.description}")
        lines.append("Relations:")
        for r in view.relations:
            desc = f" — {r.description}" if r.description else ""
            lines.append(f"  - {r.from_entity} --[{r.relation_type}]--> {r.to_entity}{desc}")
        return "\n".join(lines)

    @staticmethod
    def _format_search_result(result: SearchResult) -> str:
        """Format a ``SearchResult`` as a human-readable string."""
        if not result.hits:
            return "No results found."
        lines = ["Search Results:"]
        for hit in result.hits:
            if hit.entity:
                lines.append(
                    f"  - [entity] {hit.entity.name} ({hit.entity.entity_type}): "
                    f"{hit.entity.description} (score: {hit.score:.2f})"
                )
            elif hit.relation:
                r = hit.relation
                lines.append(
                    f"  - [relation] {r.from_entity} --[{r.relation_type}]--> "
                    f"{r.to_entity} (score: {hit.score:.2f})"
                )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Context states (2.3)
    # ------------------------------------------------------------------

    def get_context_states(self) -> list[Callable[[], ContextState | None]]:
        """Get context-state providers for the graph summary (ADR-037 §5).

        Returns:
            List with the graph-summary provider, or empty when disabled or
            not exposed on ``LLM_CONTEXT``.
        """
        if gp := _resolve(self.get_graph, GetGraph, LLM_CONTEXT):
            return [self._kg_summary_state_factory(gp)]
        return []

    def _kg_summary_state_factory(self, params: GetGraph) -> Callable[[], ContextState | None]:
        """Create the graph-summary context-state provider.

        Args:
            params: Configuration for the get_graph capability

        Returns:
            Zero-arg provider producing a summary snapshot, or ``None`` when
            the state is unavailable. Never raises.
        """
        kg_proxy = self._kg_proxy
        include_schema = params.prompt_include_schema
        include_roots = params.prompt_include_roots

        def knowledge_graph_summary_state() -> KnowledgeGraphSummaryState | None:
            try:
                view = kg_proxy.get_graph(GetGraphQuery())
                return _build_kg_summary_state(view, include_schema, include_roots)
            except Exception:
                logger.error("Failed to get knowledge graph summary state", exc_info=True)
                return None

        return knowledge_graph_summary_state

    # ------------------------------------------------------------------
    # Tools (2.4)
    # ------------------------------------------------------------------

    def get_tools(self) -> list[Callable[..., Any]]:
        """Return callable tool functions for LLM agents."""
        tools: list[Callable[..., Any]] = []

        if gp := _resolve(self.get_graph, GetGraph, TOOL_CALL):
            tools.append(self._get_graph_factory(gp))

        if not self.read_only:
            if up := _resolve(self.update_graph, UpdateGraph, TOOL_CALL):
                tools.append(self._update_graph_factory(up))

        if sp := _resolve(self.search, SearchGraph, TOOL_CALL):
            tools.append(self._search_factory(sp))

        return tools

    # ------------------------------------------------------------------
    # Commands (2.5)
    # ------------------------------------------------------------------

    def get_commands(self) -> dict[type[BaseToolParam], Callable[..., Any]]:
        """Return command mappings for inter-agent orchestration."""
        commands: dict[type[BaseToolParam], Callable[..., Any]] = {}

        if gp := _resolve(self.get_graph, GetGraph, COMMAND):
            commands[GetGraph] = self._get_graph_factory(gp)

        if sp := _resolve(self.search, SearchGraph, COMMAND):
            commands[SearchGraph] = self._search_command_factory(sp)

        return commands

    # ------------------------------------------------------------------
    # Factory closures (2.6, 2.7, 2.8)
    # ------------------------------------------------------------------

    def _get_graph_factory(self, params: GetGraph) -> Callable[..., Any]:
        """Return a closure that fetches and formats the graph."""
        kg_proxy = self._kg_proxy
        format_view = self._format_graph_view

        def get_graph() -> str:
            """Get the current knowledge graph."""
            view = kg_proxy.get_graph(GetGraphQuery())
            return format_view(view)

        get_graph.__doc__ = params.format_docstring(get_graph.__doc__)
        return get_graph

    def _update_graph_factory(self, params: UpdateGraph) -> Callable[..., Any]:
        """Return a closure that applies graph mutations."""
        kg_proxy = self._kg_proxy

        def update_graph(update: ManageGraph) -> str:
            """Update the knowledge graph (create/update/delete entities & relations).

            Use this tool to add new entities, update existing ones, create or
            remove relations, and delete entities from the knowledge graph."""
            if not (
                update.create_entities
                or update.update_entities
                or update.delete_entities
                or update.create_relations
                or update.delete_relations
            ):
                raise RetriableError(
                    "update_graph received no operation, so nothing was changed. Pass at "
                    "least one of create_entities, update_entities, delete_entities, "
                    "create_relations, delete_relations. This tool only edits the graph: "
                    "a reply to a teammate goes in your final answer, not here."
                )
            return kg_proxy.update_graph(update)

        update_graph.__doc__ = params.format_docstring(update_graph.__doc__)
        return update_graph

    def _search_factory(self, params: SearchGraph) -> Callable[..., Any]:
        """Return the ``search_graph`` tool closure, which takes a ``SearchQuery``."""
        search = self._graph_searcher()

        def search_graph(query: SearchQuery) -> str:
            """Search the knowledge graph by keyword, vector, or hybrid mode."""
            return search(query)

        search_graph.__doc__ = params.format_docstring(search_graph.__doc__)
        return search_graph

    def _search_command_factory(self, params: SearchGraph) -> Callable[..., Any]:
        """Return the ``/search_graph`` command closure: options, then free text.

        The tool's ``SearchQuery`` is a model no text token can produce, so the
        command gets its own closure: every other ``SearchQuery`` field is a
        ``name=value`` option with ``SearchQuery``'s own default — hybrid mode,
        and ``None`` budgets the actor resolves from the card's settings — and the
        rest of the line becomes the query. Both closures run the same
        :meth:`_graph_searcher`.
        """
        search = self._graph_searcher()

        def search_graph(
            mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
            top_k: int | None = None,
            include_neighbors: bool = False,
            include_edges: bool = False,
            find_paths: bool = False,
            score_threshold: float | None = None,
            *,
            query: RestOfLine,
        ) -> str:
            """Search the knowledge graph — options, then the rest of the line is the query.

            Example: /search_graph mailing list

            Args:
                mode: "hybrid" (default) = keyword + vector,
                    "keyword" = substring only, "vector" = semantic only.
                top_k: Max hits; the card's configured default when omitted.
                include_neighbors: Add 1-hop neighbors of entity hits.
                include_edges: Add relations connected to entity hits.
                find_paths: BFS shortest paths between the top 5 entity hits
                    (max 10 pairs).
                score_threshold: Min cosine similarity; the card's configured
                    default when omitted.
                query: What to search for.
            """
            return search(
                SearchQuery(
                    query=query,
                    mode=mode,
                    top_k=top_k,
                    include_neighbors=include_neighbors,
                    include_edges=include_edges,
                    find_paths=find_paths,
                    score_threshold=score_threshold,
                )
            )

        search_graph.__doc__ = params.format_docstring(search_graph.__doc__)
        return search_graph

    def _graph_searcher(self) -> Callable[[SearchQuery], str]:
        """The guard-and-search sequence both ``search_graph`` callables run.

        **The semantic-disabled sentence is answered here, on the card, and not in
        the actor** — the opposite of where ``PlanActor`` answers it, for a
        structural reason. ``KnowledgeGraphActor.search`` returns a
        ``SearchResult`` model, which has no channel for a sentence, and
        :meth:`_format_search_result` renders an empty one as "No results found."
        — an assertion about the graph rather than about the configuration.

        The verdict is captured as a plain ``bool``, beside the existing
        ``kg_proxy`` and ``format_result`` captures and for the same reason: a
        closure holding ``self`` would be an edge back to the card (ADR-030).
        """
        kg_proxy = self._kg_proxy
        format_result = self._format_search_result
        semantic_disabled = resolve_store_param(self.vector_store) is None

        def search(query: SearchQuery) -> str:
            if semantic_disabled and query.mode == "vector":
                return SEMANTIC_DISABLED
            result = kg_proxy.search(query)
            return format_result(result)

        return search
