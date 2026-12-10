"""Unit tests for InMemoryBackend."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pytest

from akgentic.tool.vector_store.backends.inmemory import InMemoryBackend, _entry_matches
from akgentic.tool.vector_store.protocol import (
    PATH_PREFIX_REJECTED,
    CollectionStatus,
    SearchHit,
    VectorStoreParam,
)
from akgentic.tool.vector_store.vector import VectorEntry

if TYPE_CHECKING:
    from collections.abc import Callable

    from akgentic.tool.vector_store.protocol import VectorStoreService

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def backend() -> InMemoryBackend:
    """Return a fresh InMemoryBackend instance."""
    return InMemoryBackend()


@pytest.fixture()
def config() -> VectorStoreParam:
    """Return a default VectorStoreParam."""
    return VectorStoreParam()


def _make_entry(ref_id: str, vector: list[float], text: str = "test") -> VectorEntry:
    """Helper to create a VectorEntry."""
    return VectorEntry(ref_type="test", ref_id=ref_id, text=text, vector=vector)


# ---------------------------------------------------------------------------
# create_collection
# ---------------------------------------------------------------------------


class TestCreateCollection:
    """Tests for create_collection."""

    def test_creates_new_collection(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC3: create_collection creates a new collection."""
        backend.create_collection("col1", config)
        # Verify collection exists by searching (should return empty results)
        result = backend.search("col1", [0.0, 0.0, 0.0], top_k=5)
        assert result.hits == []
        assert result.status == CollectionStatus.READY

    def test_idempotent(self, backend: InMemoryBackend, config: VectorStoreParam) -> None:
        """AC3: second call with same name is no-op, does not reset data."""
        backend.create_collection("col1", config)
        backend.add("col1", [_make_entry("e1", [1.0, 0.0, 0.0])])

        # Second create_collection should be a no-op
        backend.create_collection("col1", config)

        result = backend.search("col1", [1.0, 0.0, 0.0], top_k=5)
        assert len(result.hits) == 1
        assert result.hits[0].ref_id == "e1"


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------


class TestAdd:
    """Tests for add."""

    def test_inserts_entries_searchable(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC4: add inserts entries and they are searchable."""
        backend.create_collection("col1", config)
        entries = [
            _make_entry("e1", [1.0, 0.0, 0.0], text="hello"),
            _make_entry("e2", [0.0, 1.0, 0.0], text="world"),
        ]
        backend.add("col1", entries)
        result = backend.search("col1", [1.0, 0.0, 0.0], top_k=5)
        assert len(result.hits) == 2
        assert result.hits[0].ref_id == "e1"

    def test_nonexistent_collection_raises(self, backend: InMemoryBackend) -> None:
        """AC12: add to non-existent collection raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            backend.add("missing", [_make_entry("e1", [1.0])])


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------


class TestRemove:
    """Tests for remove."""

    def test_removes_entries(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC5: remove deletes entries by ref_ids."""
        backend.create_collection("col1", config)
        backend.add("col1", [
            _make_entry("e1", [1.0, 0.0]),
            _make_entry("e2", [0.0, 1.0]),
        ])
        backend.remove("col1", ["e1"])
        result = backend.search("col1", [1.0, 0.0], top_k=5)
        assert len(result.hits) == 1
        assert result.hits[0].ref_id == "e2"

    def test_nonexistent_collection_raises(self, backend: InMemoryBackend) -> None:
        """AC12: remove from non-existent collection raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            backend.remove("missing", ["e1"])


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


class TestSearch:
    """Tests for search."""

    def test_returns_search_result_with_correct_fields(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC6: search returns SearchResult with correct SearchHit fields."""
        backend.create_collection("col1", config)
        backend.add("col1", [_make_entry("e1", [1.0, 0.0], text="hello")])
        result = backend.search("col1", [1.0, 0.0], top_k=5)
        assert len(result.hits) == 1
        hit = result.hits[0]
        assert hit.ref_type == "test"
        assert hit.ref_id == "e1"
        assert hit.text == "hello"
        assert isinstance(hit.score, float)
        assert result.status == CollectionStatus.READY

    def test_ranked_by_cosine_similarity(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC6: results ranked by cosine similarity (highest first)."""
        backend.create_collection("col1", config)
        backend.add("col1", [
            _make_entry("far", [0.0, 1.0, 0.0]),
            _make_entry("close", [1.0, 0.0, 0.0]),
            _make_entry("mid", [0.7, 0.7, 0.0]),
        ])
        result = backend.search("col1", [1.0, 0.0, 0.0], top_k=3)
        scores = [h.score for h in result.hits]
        assert scores == sorted(scores, reverse=True)
        assert result.hits[0].ref_id == "close"

    def test_empty_collection_returns_empty_hits(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """search on empty collection returns empty hits with READY status."""
        backend.create_collection("col1", config)
        result = backend.search("col1", [1.0, 0.0], top_k=5)
        assert result.hits == []
        assert result.status == CollectionStatus.READY

    def test_nonexistent_collection_raises(self, backend: InMemoryBackend) -> None:
        """AC12: search on non-existent collection raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            backend.search("missing", [1.0], top_k=5)

    def test_respects_top_k(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """search respects top_k limit."""
        backend.create_collection("col1", config)
        backend.add("col1", [
            _make_entry("e1", [1.0, 0.0]),
            _make_entry("e2", [0.9, 0.1]),
            _make_entry("e3", [0.8, 0.2]),
        ])
        result = backend.search("col1", [1.0, 0.0], top_k=2)
        assert len(result.hits) == 2


# ---------------------------------------------------------------------------
# actor_state snapshot
# ---------------------------------------------------------------------------


class TestActorStatePersistence:
    """Tests for get_state / restore_state round-trip."""

    def test_round_trip(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """AC8: get_state / restore_state round-trip preserves data."""
        backend.create_collection("col1", config)
        backend.add("col1", [
            _make_entry("e1", [1.0, 0.0, 0.0], text="alpha"),
            _make_entry("e2", [0.0, 1.0, 0.0], text="beta"),
        ])

        state = backend.get_state()

        restored = InMemoryBackend()
        restored.restore_state(state)

        result = restored.search("col1", [1.0, 0.0, 0.0], top_k=5)
        assert len(result.hits) == 2
        assert result.hits[0].ref_id == "e1"
        assert result.hits[0].text == "alpha"

    def test_state_includes_config(
        self, backend: InMemoryBackend
    ) -> None:
        """get_state includes collection config."""
        cfg = VectorStoreParam(dimension=768, tenant="team-42")
        backend.create_collection("col1", cfg)

        state = backend.get_state()
        assert state["collections"]["col1"]["config"]["dimension"] == 768
        assert state["collections"]["col1"]["config"]["tenant"] == "team-42"


# ---------------------------------------------------------------------------
# Multi-collection independence
# ---------------------------------------------------------------------------


class TestMultipleCollections:
    """Tests for collection independence."""

    def test_collections_are_independent(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """Adding to one collection does not affect another."""
        backend.create_collection("col1", config)
        backend.create_collection("col2", config)

        backend.add("col1", [_make_entry("e1", [1.0, 0.0])])
        backend.add("col2", [_make_entry("e2", [0.0, 1.0])])

        result1 = backend.search("col1", [1.0, 0.0], top_k=5)
        result2 = backend.search("col2", [0.0, 1.0], top_k=5)

        assert len(result1.hits) == 1
        assert result1.hits[0].ref_id == "e1"
        assert len(result2.hits) == 1
        assert result2.hits[0].ref_id == "e2"


# ---------------------------------------------------------------------------
# Cosine similarity correctness
# ---------------------------------------------------------------------------


class TestProtocolConformance:
    """Verify InMemoryBackend satisfies VectorStoreService structurally."""

    def test_satisfies_vector_store_service_protocol(self) -> None:
        """AC1: InMemoryBackend structurally implements VectorStoreService."""
        backend = InMemoryBackend()
        # Structural subtyping check: assign to protocol-typed variable
        svc: VectorStoreService = backend
        assert svc is backend


class TestRestoreStateEdgeCases:
    """Edge case tests for restore_state."""

    def test_restore_empty_state(self, backend: InMemoryBackend) -> None:
        """restore_state with empty collections dict clears existing data."""
        config = VectorStoreParam()
        backend.create_collection("col1", config)
        backend.add("col1", [_make_entry("e1", [1.0, 0.0])])

        backend.restore_state({"collections": {}})

        with pytest.raises(ValueError, match="does not exist"):
            backend.search("col1", [1.0, 0.0], top_k=5)

    def test_restore_state_missing_collections_key(self) -> None:
        """restore_state with empty dict treats it as no collections."""
        backend = InMemoryBackend()
        backend.restore_state({})
        # Backend should be empty — no collections at all
        with pytest.raises(ValueError, match="does not exist"):
            backend.search("anything", [1.0], top_k=1)


class TestCosineCorrectness:
    """Verify cosine similarity scores are mathematically correct."""

    def test_identical_vectors_score_one(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """Identical vectors should have cosine similarity ~1.0."""
        backend.create_collection("col1", config)
        backend.add("col1", [_make_entry("e1", [1.0, 0.0, 0.0])])
        result = backend.search("col1", [1.0, 0.0, 0.0], top_k=1)
        assert math.isclose(result.hits[0].score, 1.0, abs_tol=1e-9)

    def test_orthogonal_vectors_score_zero(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """Orthogonal vectors should have cosine similarity ~0.0."""
        backend.create_collection("col1", config)
        backend.add("col1", [_make_entry("e1", [0.0, 1.0, 0.0])])
        result = backend.search("col1", [1.0, 0.0, 0.0], top_k=1)
        assert math.isclose(result.hits[0].score, 0.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# scope / path / ordinal predicates
# ---------------------------------------------------------------------------


def _scoped(
    ref_id: str,
    vector: list[float],
    scope: str | None = None,
    path: str | None = None,
    ordinal: int | None = None,
) -> VectorEntry:
    """Build an entry carrying the workspace metadata dimension."""
    return VectorEntry(
        ref_type="chunk",
        ref_id=ref_id,
        text=f"text-{ref_id}",
        vector=vector,
        scope=scope,
        path=path,
        ordinal=ordinal,
    )


class TestScopeAndPathFilters:
    """Both predicates narrow search and remove, and both default to no filter."""

    @pytest.fixture()
    def two_scopes(self, backend: InMemoryBackend, config: VectorStoreParam) -> InMemoryBackend:
        """A collection holding three entries in scope A and three in scope B."""
        backend.create_collection("ws", config)
        backend.add(
            "ws",
            [
                _scoped("a1", [1.0, 0.0], scope="A", path="docs/one.md", ordinal=0),
                _scoped("a2", [0.99, 0.01], scope="A", path="docs/two.md", ordinal=1),
                _scoped("a3", [0.98, 0.02], scope="A", path="notes/three.md", ordinal=2),
                _scoped("b1", [1.0, 0.0], scope="B", path="docs/one.md", ordinal=0),
                _scoped("b2", [0.99, 0.01], scope="B", path="docs/two.md", ordinal=1),
                _scoped("b3", [0.98, 0.02], scope="B", path="docs/three.md", ordinal=2),
            ],
        )
        return backend

    def test_search_returns_only_the_requested_scope(
        self, two_scopes: InMemoryBackend
    ) -> None:
        """Every hit belongs to the scope that was asked for."""
        result = two_scopes.search("ws", [1.0, 0.0], top_k=10, scope="A")
        assert {h.ref_id for h in result.hits} == {"a1", "a2", "a3"}

    def test_scoped_search_returns_a_full_top_k_of_its_own(
        self, two_scopes: InMemoryBackend
    ) -> None:
        """The predicate is applied before the cut, not after it.

        The two scopes interleave by score, so filtering an already-cut top-3 would
        return two of scope A's entries; filtering first returns three.
        """
        result = two_scopes.search("ws", [1.0, 0.0], top_k=3, scope="A")
        assert len(result.hits) == 3
        assert {h.ref_id for h in result.hits} == {"a1", "a2", "a3"}

    def test_path_prefix_filters(self, two_scopes: InMemoryBackend) -> None:
        """path_prefix keeps only entries under that prefix."""
        result = two_scopes.search("ws", [1.0, 0.0], top_k=10, path_prefix="docs/")
        assert {h.ref_id for h in result.hits} == {"a1", "a2", "b1", "b2", "b3"}

    def test_both_predicates_conjoin(self, two_scopes: InMemoryBackend) -> None:
        """scope and path_prefix narrow together, not separately."""
        result = two_scopes.search("ws", [1.0, 0.0], top_k=10, scope="A", path_prefix="docs/")
        assert {h.ref_id for h in result.hits} == {"a1", "a2"}

    def test_no_predicate_returns_everything(self, two_scopes: InMemoryBackend) -> None:
        """The default is exactly the behaviour that existed before the fields."""
        result = two_scopes.search("ws", [1.0, 0.0], top_k=10)
        assert len(result.hits) == 6

    def test_entry_without_a_path_never_matches_a_prefix(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """A planning entry sets no path and must not answer a path-scoped search."""
        backend.create_collection("mixed", config)
        backend.add("mixed", [_make_entry("plain", [1.0, 0.0])])

        result = backend.search("mixed", [1.0, 0.0], top_k=5, path_prefix="docs/")
        assert result.hits == []

    def test_hits_carry_the_three_fields_back(self, two_scopes: InMemoryBackend) -> None:
        """_map_search_hits copies scope, path and ordinal onto the hit."""
        result = two_scopes.search("ws", [1.0, 0.0], top_k=1, scope="B", path_prefix="docs/th")
        assert len(result.hits) == 1
        hit = result.hits[0]
        assert hit.ref_id == "b3"
        assert hit.scope == "B"
        assert hit.path == "docs/three.md"
        assert hit.ordinal == 2

    def test_hits_carry_none_when_the_entry_sets_nothing(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """An entry from planning or the knowledge graph reads back unchanged."""
        backend.create_collection("plain", config)
        backend.add("plain", [_make_entry("e1", [1.0, 0.0])])

        hit = backend.search("plain", [1.0, 0.0], top_k=1).hits[0]
        assert hit.scope is None
        assert hit.path is None
        assert hit.ordinal is None

    def test_remove_by_scope_spares_the_other_scope(
        self, two_scopes: InMemoryBackend
    ) -> None:
        """remove(scope=...) is a scalpel: scope B survives intact and searchable."""
        two_scopes.remove("ws", ["a1", "a2", "a3", "b1", "b2", "b3"], scope="A")

        result = two_scopes.search("ws", [1.0, 0.0], top_k=10)
        assert {h.ref_id for h in result.hits} == {"b1", "b2", "b3"}

    def test_remove_by_path_prefix(self, two_scopes: InMemoryBackend) -> None:
        """path_prefix narrows a removal the same way it narrows a search."""
        two_scopes.remove("ws", ["a1", "a2", "a3"], path_prefix="docs/")

        result = two_scopes.search("ws", [1.0, 0.0], top_k=10, scope="A")
        assert {h.ref_id for h in result.hits} == {"a3"}

    def test_remove_without_predicates_removes_every_listed_id(
        self, two_scopes: InMemoryBackend
    ) -> None:
        """The default removal is exactly what it was before the fields."""
        two_scopes.remove("ws", ["a1", "b1"])

        result = two_scopes.search("ws", [1.0, 0.0], top_k=10)
        assert {h.ref_id for h in result.hits} == {"a2", "a3", "b2", "b3"}

    def test_remove_by_scope_spares_a_colliding_ref_id_in_another_scope(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """Two scopes, one shared ref_id: only the named scope's entry goes.

        The case the scalpel exists for. Resolving the predicate to a set of ref_ids
        and handing that to the index removes both entries, because the index can only
        match on the id — the surviving scope loses a chunk it never named. Weaviate
        conjoins the predicates in the cluster and has always been precise here; this
        is what makes the in-memory backend agree with it.
        """
        backend.create_collection("ws", config)
        backend.add(
            "ws",
            [
                _scoped("shared", [1.0, 0.0], scope="A", path="docs/one.md", ordinal=0),
                _scoped("shared", [0.99, 0.01], scope="B", path="docs/one.md", ordinal=0),
            ],
        )

        backend.remove("ws", ["shared"], scope="A")

        hits = backend.search("ws", [1.0, 0.0], top_k=10).hits
        assert [h.scope for h in hits] == ["B"]


class TestPathPrefixWildcardsAreRefused:
    """A ``path_prefix`` carrying ``*`` or ``?`` is refused, not interpreted.

    Both characters are legal in a POSIX filename, both are wildcards in Weaviate's
    ``Like`` and neither is one to ``str.startswith``. The rejection lives on both
    backends so the two cannot answer the same query differently — and ``remove()``
    is the sharp case: a ``*`` widens a deletion on Weaviate and narrows it to
    nothing here.
    """

    @pytest.fixture()
    def one_doc(self, backend: InMemoryBackend, config: VectorStoreParam) -> InMemoryBackend:
        """A collection holding a single entry under ``docs/``."""
        backend.create_collection("ws", config)
        backend.add(
            "ws", [_scoped("a1", [1.0, 0.0], scope="A", path="docs/one.md", ordinal=0)]
        )
        return backend

    @pytest.mark.parametrize("prefix", ["docs/*", "docs/?ne.md", "*", "?"])
    def test_search_refuses_a_wildcard_prefix(
        self, one_doc: InMemoryBackend, prefix: str
    ) -> None:
        """search() raises rather than silently reading the wildcard literally."""
        with pytest.raises(ValueError, match="path_prefix cannot contain"):
            one_doc.search("ws", [1.0, 0.0], top_k=10, path_prefix=prefix)

    @pytest.mark.parametrize("prefix", ["docs/*", "docs/?ne.md", "*", "?"])
    def test_remove_refuses_a_wildcard_prefix(
        self, one_doc: InMemoryBackend, prefix: str
    ) -> None:
        """remove() raises rather than silently deleting nothing."""
        with pytest.raises(ValueError, match="path_prefix cannot contain"):
            one_doc.remove("ws", ["a1"], path_prefix=prefix)

    def test_the_refused_query_leaves_the_collection_untouched(
        self, one_doc: InMemoryBackend
    ) -> None:
        """The guard runs before the index is reached, so a refusal removes nothing."""
        with pytest.raises(ValueError, match="path_prefix cannot contain"):
            one_doc.remove("ws", ["a1"], path_prefix="docs/*")

        assert [h.ref_id for h in one_doc.search("ws", [1.0, 0.0], top_k=10).hits] == ["a1"]

    def test_the_message_is_the_one_both_backends_share(
        self, one_doc: InMemoryBackend
    ) -> None:
        """Identical wording wherever a prefix is refused — ADR-045 §5's ask."""
        with pytest.raises(ValueError) as excinfo:
            one_doc.search("ws", [1.0, 0.0], top_k=10, path_prefix="docs/*")
        assert str(excinfo.value) == PATH_PREFIX_REJECTED

    def test_the_real_matcher_reads_a_wildcard_literally(self) -> None:
        """Why the rejection exists, asserted against the matcher itself.

        ``_entry_matches`` is what a search and a removal actually filter with. It
        is ``str.startswith``, so ``docs/*`` matches a file *named* ``docs/*…`` and
        nothing else — while the same prefix on Weaviate's ``like('docs/**')``
        matches every file under ``docs/``. Unguarded, one query means two things.
        """
        under_docs = _scoped("a1", [1.0, 0.0], scope="A", path="docs/one.md", ordinal=0)
        literal_star = _scoped("a2", [1.0, 0.0], scope="A", path="docs/*.md", ordinal=1)

        assert _entry_matches(under_docs, None, "docs/") is True
        assert _entry_matches(under_docs, None, "docs/*") is False
        assert _entry_matches(literal_star, None, "docs/*") is True

    @pytest.mark.parametrize("prefix", [None, "", "docs/"])
    def test_a_clean_prefix_is_untouched(
        self, one_doc: InMemoryBackend, prefix: str | None
    ) -> None:
        """The guard refuses two characters and nothing else, including the empty one."""
        assert one_doc.search("ws", [1.0, 0.0], top_k=10, path_prefix=prefix).hits


# ---------------------------------------------------------------------------
# The shared collection needs a scope here too
# ---------------------------------------------------------------------------


class TestASharedCollectionRefusesAnUnscopedQuery:
    """This backend has no team predicate to lose, and still carries the guard.

    One team may hold two ``WorkspaceTool`` cards on two trees, so an unscoped
    query crosses a boundary here as well. Putting the rule on all three backends
    is also what lets the suite exercise it without a cluster.
    """

    @pytest.fixture()
    def shared(self, config: VectorStoreParam) -> InMemoryBackend:
        """A backend holding the shared workspace collection with one entry in it."""
        store = InMemoryBackend()
        store.create_collection("workspace_chunks", config)
        store.add(
            "workspace_chunks",
            [
                VectorEntry(
                    ref_type="chunk",
                    ref_id="c1",
                    text="hello",
                    vector=[1.0, 0.0],
                    scope="u/t",
                    path="docs/one.md",
                )
            ],
        )
        return store

    def test_search_without_a_scope_is_refused(self, shared: InMemoryBackend) -> None:
        with pytest.raises(ValueError, match="workspace_chunks") as excinfo:
            shared.search("workspace_chunks", [1.0, 0.0], top_k=3)

        assert "scope" in str(excinfo.value)

    def test_remove_without_a_scope_is_refused(self, shared: InMemoryBackend) -> None:
        with pytest.raises(ValueError, match="workspace_chunks"):
            shared.remove("workspace_chunks", ["c1"])

    def test_the_entry_survives_the_refused_removal(self, shared: InMemoryBackend) -> None:
        """The guard runs before anything is touched, so nothing was half-deleted."""
        with pytest.raises(ValueError):
            shared.remove("workspace_chunks", ["c1"])

        assert shared.search("workspace_chunks", [1.0, 0.0], top_k=3, scope="u/t").hits

    def test_a_scoped_search_works(self, shared: InMemoryBackend) -> None:
        hits = shared.search("workspace_chunks", [1.0, 0.0], top_k=3, scope="u/t").hits
        assert [hit.ref_id for hit in hits] == ["c1"]

    def test_a_scoped_removal_works(self, shared: InMemoryBackend) -> None:
        shared.remove("workspace_chunks", ["c1"], scope="u/t")
        assert shared.search("workspace_chunks", [1.0, 0.0], top_k=3, scope="u/t").hits == []

    def test_a_team_scoped_collection_needs_no_scope(
        self, backend: InMemoryBackend, config: VectorStoreParam
    ) -> None:
        """``planning`` is unaffected: an unscoped query there is still bounded."""
        backend.create_collection("planning", config)
        assert backend.search("planning", [1.0, 0.0], top_k=3).hits == []
        backend.remove("planning", ["nothing"])  # does not raise


# ---------------------------------------------------------------------------
# keyword_search — the lexical leg, over the rows search sees
# ---------------------------------------------------------------------------


def _chunk(
    ref_id: str,
    text: str,
    scope: str | None = None,
    path: str | None = None,
    ordinal: int | None = None,
) -> VectorEntry:
    """An entry whose text is the subject; every vector is the same unit vector."""
    return VectorEntry(
        ref_type="chunk",
        ref_id=ref_id,
        text=text,
        vector=[1.0, 0.0],
        scope=scope,
        path=path,
        ordinal=ordinal,
    )


class TestKeywordSearch:
    """``keyword_search``: a case-insensitive substring test, over the rows ``search`` sees.

    Written against a ``fresh`` factory rather than the ``backend`` fixture so the
    local backend's suite runs every spec here unchanged, over its own files: the
    two backends share the rule (``_keyword_hits``) and must share its behaviour.
    """

    @pytest.fixture()
    def fresh(self) -> Callable[[], VectorStoreService]:
        """Build one more backend; for this backend every call is a separate team."""
        return InMemoryBackend

    @pytest.fixture()
    def two_instances(self) -> tuple[VectorStoreService, VectorStoreService]:
        """Two backends that belong to two teams."""
        return InMemoryBackend(), InMemoryBackend()

    @staticmethod
    def _holding(
        store: VectorStoreService, collection: str, *entries: VectorEntry
    ) -> VectorStoreService:
        store.create_collection(collection, VectorStoreParam(dimension=2))
        store.add(collection, list(entries))
        return store

    @staticmethod
    def _ids(store: VectorStoreService, query: str, **kwargs: Any) -> list[str]:
        collection = kwargs.pop("collection", "planning")
        top_k = kwargs.pop("top_k", 10)
        hits = store.keyword_search(collection, query, top_k, **kwargs).hits
        return [hit.ref_id for hit in hits]

    def test_a_term_matches_case_insensitively_as_a_substring(
        self, fresh: Callable[[], VectorStoreService]
    ) -> None:
        store = self._holding(
            fresh(),
            "planning",
            _chunk("pay", "Payments due on Friday"),
            _chunk("fore", "Forecasting the quarter"),
            _chunk("none", "nothing relevant"),
        )

        assert self._ids(store, "PAYMENT") == ["pay"]
        assert self._ids(store, "forecast") == ["fore"]

    def test_any_one_term_is_enough(self, fresh: Callable[[], VectorStoreService]) -> None:
        store = self._holding(
            fresh(), "planning", _chunk("refund", "the refund policy"), _chunk("none", "nothing")
        )

        assert self._ids(store, "bicycle refund") == ["refund"]

    def test_a_hit_carries_text_path_ordinal_scope_and_score_one(
        self, fresh: Callable[[], VectorStoreService]
    ) -> None:
        store = self._holding(
            fresh(), "planning", _chunk("c1", "the payment terms", "A", "reports/a.md", 3)
        )

        result = store.keyword_search("planning", "payment", 5)

        assert result.status is CollectionStatus.READY
        assert result.hits == [
            SearchHit(
                ref_type="chunk",
                ref_id="c1",
                text="the payment terms",
                score=1.0,
                scope="A",
                path="reports/a.md",
                ordinal=3,
            )
        ]

    def test_a_blank_query_matches_nothing(self, fresh: Callable[[], VectorStoreService]) -> None:
        store = self._holding(fresh(), "planning", _chunk("c1", "anything at all"))

        assert self._ids(store, "   ") == []
        assert self._ids(store, "") == []

    def test_top_k_cuts_the_hits(self, fresh: Callable[[], VectorStoreService]) -> None:
        store = self._holding(
            fresh(),
            "planning",
            _chunk("c1", "alpha one"),
            _chunk("c2", "alpha two"),
            _chunk("c3", "alpha three"),
        )

        assert self._ids(store, "alpha", top_k=2) == ["c1", "c2"]

    def test_a_ref_id_answers_once(self, fresh: Callable[[], VectorStoreService]) -> None:
        """Two rows under one ``ref_id`` (two scopes) are one hit, the first one met."""
        store = self._holding(
            fresh(),
            "planning",
            _chunk("same", "alpha in A", "A", "a.md"),
            _chunk("same", "alpha in B", "B", "a.md"),
        )

        hits = store.keyword_search("planning", "alpha", 10).hits

        assert [(hit.ref_id, hit.scope) for hit in hits] == [("same", "A")]

    def test_the_keyword_query_sees_exactly_the_rows_search_sees(
        self, fresh: Callable[[], VectorStoreService]
    ) -> None:
        """The isolation-parity spec: every predicate ``search`` has, the keyword query has.

        Every entry's text carries ``alpha``, so the keyword rule matches all of them
        and only the predicates decide. Every entry has the same vector, so a
        similarity search with ``top_k`` = the entry count returns exactly the rows
        its predicates let through. Asserting "scope B is absent" would pin only
        the predicate the author thought of; asserting equality with ``search``
        pins every one it has, and any it gains.
        """
        store = fresh()
        for collection in ("workspace_chunks", "planning"):
            self._holding(
                store,
                collection,
                _chunk(f"{collection}-a1", "alpha", "A", "reports/a.md", 0),
                _chunk(f"{collection}-a2", "alpha", "A", "notes/b.md", 0),
                _chunk(f"{collection}-b1", "alpha", "B", "reports/a.md", 0),
                _chunk(f"{collection}-b2", "alpha", "B", "notes/b.md", 0),
            )
        grid = [
            (collection, scope, prefix)
            for collection, scopes in (
                ("workspace_chunks", ("A", "B")),
                ("planning", (None, "A", "B")),
            )
            for scope in scopes
            for prefix in (None, "reports/")
        ]

        for collection, scope, prefix in grid:
            keyword = store.keyword_search(collection, "alpha", 4, scope=scope, path_prefix=prefix)
            similar = store.search(collection, [1.0, 0.0], 4, scope=scope, path_prefix=prefix)
            cell = (collection, scope, prefix)
            seen = {hit.ref_id for hit in similar.hits}
            assert {hit.ref_id for hit in keyword.hits} == seen, cell
            assert keyword.hits, cell

    def test_a_shared_collection_refuses_an_unscoped_keyword_query(
        self, fresh: Callable[[], VectorStoreService]
    ) -> None:
        store = self._holding(fresh(), "workspace_chunks", _chunk("c1", "alpha", "A", "a.md"))

        with pytest.raises(ValueError, match="workspace_chunks"):
            store.keyword_search("workspace_chunks", "alpha", 5)

    @pytest.mark.parametrize("prefix", ["docs/*", "docs/?ne.md"])
    def test_a_wildcard_prefix_is_refused(
        self, fresh: Callable[[], VectorStoreService], prefix: str
    ) -> None:
        store = self._holding(fresh(), "planning", _chunk("c1", "alpha", "A", "docs/one.md"))

        with pytest.raises(ValueError) as excinfo:
            store.keyword_search("planning", "alpha", 5, path_prefix=prefix)
        assert str(excinfo.value) == PATH_PREFIX_REJECTED

    def test_a_collection_never_created_raises(
        self, fresh: Callable[[], VectorStoreService]
    ) -> None:
        with pytest.raises(ValueError, match="does not exist"):
            fresh().keyword_search("planning", "alpha", 5)

    def test_two_instances_share_no_rows(
        self, two_instances: tuple[VectorStoreService, VectorStoreService]
    ) -> None:
        """Team isolation is structural here: one backend per team, no team predicate.

        Cheap, and green under every mutation of the predicate above — it pins the
        structure (team B's instance does not hold team A's rows), not a filter.
        """
        team_a, team_b = two_instances
        self._holding(team_a, "planning", _chunk("secret", "alpha of team A"))
        self._holding(team_b, "planning")

        assert self._ids(team_a, "alpha") == ["secret"]
        assert self._ids(team_b, "alpha") == []
