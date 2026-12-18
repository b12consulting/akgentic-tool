"""Unit tests for WeaviateBackend with mocked Weaviate client.

Covers: protocol compliance, create_collection (idempotent), add, remove,
search, multi-tenancy, team_id metadata, and the
client-taking constructor (the shared client, separate bookkeeping, and the
per-call batch context). The client cache itself is specified in
``test_client.py``.
"""

from __future__ import annotations

import inspect
import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from akgentic.tool.vector_store.backends.weaviate import WEAVIATE_API_KEY_ENV, WEAVIATE_URL_ENV

if TYPE_CHECKING:
    # Only under TYPE_CHECKING: at runtime the mock ``weaviate`` module must be
    # installed into ``sys.modules`` before this module is imported.
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
    from akgentic.tool.vector_store.protocol import VectorStoreConfig, VectorStoreParam

# ---------------------------------------------------------------------------
# Recording Filter double
# ---------------------------------------------------------------------------


class _RecordedFilter:
    """A predicate the backend built, kept as the legs it is made of.

    The real ``Filter`` returns an opaque object, and a double that collapses
    every predicate to one sentinel string cannot tell ``ref_id`` from
    ``team_id``, cannot represent a conjunction, and passes just as happily
    against a query carrying no team predicate at all.
    """

    def __init__(self, legs: list[tuple[str, str, Any]]) -> None:
        self.legs = list(legs)

    def __and__(self, other: _RecordedFilter) -> _RecordedFilter:
        """Conjoin two predicates, keeping every leg in the order written."""
        return _RecordedFilter([*self.legs, *other.legs])

    def __repr__(self) -> str:
        return f"_RecordedFilter({self.legs!r})"


class _RecordedProperty:
    """Builder bound to one property name, as ``Filter.by_property`` returns."""

    def __init__(self, name: str) -> None:
        self._name = name

    def equal(self, value: Any) -> _RecordedFilter:
        """Record an equality leg on this property."""
        return _RecordedFilter([(self._name, "equal", value)])

    def contains_any(self, values: list[str]) -> _RecordedFilter:
        """Record a membership leg on this property."""
        return _RecordedFilter([(self._name, "contains_any", list(values))])

    def like(self, pattern: str) -> _RecordedFilter:
        """Record a wildcard leg on this property, as a path-prefix filter uses."""
        return _RecordedFilter([(self._name, "like", pattern)])


def _legs(predicate: Any) -> list[tuple[str, str, Any]]:
    """Flatten what was sent to the cluster into its recorded legs."""
    assert isinstance(predicate, _RecordedFilter), f"not a recorded predicate: {predicate!r}"
    return predicate.legs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_weaviate_module() -> MagicMock:
    """Build a mock ``weaviate`` module tree that satisfies WeaviateBackend imports."""
    mock_weaviate = MagicMock()

    # weaviate.connect_to_custom returns a mock client
    mock_client = MagicMock()
    mock_weaviate.connect_to_custom.return_value = mock_client

    # weaviate.auth.AuthApiKey
    mock_weaviate.auth = MagicMock()
    mock_weaviate.auth.AuthApiKey.return_value = MagicMock()

    # weaviate.classes.config
    mock_config = MagicMock()
    mock_config.Configure.Vectors.self_provided.return_value = "self_provided_vectors"
    mock_config.Configure.multi_tenancy.return_value = "multi_tenancy_config"
    mock_config.DataType.TEXT = "TEXT"
    mock_config.DataType.INT = "INT"
    mock_config.Tokenization.FIELD = "FIELD"
    mock_config.Property = MagicMock(side_effect=lambda **kw: kw)
    mock_weaviate.classes = MagicMock()
    mock_weaviate.classes.config = mock_config

    # weaviate.classes.tenants
    mock_tenants_mod = MagicMock()
    mock_tenants_mod.Tenant = MagicMock(side_effect=lambda name: f"Tenant({name})")
    mock_weaviate.classes.tenants = mock_tenants_mod

    # weaviate.classes.query
    mock_query_mod = MagicMock()
    mock_query_mod.MetadataQuery.return_value = "metadata_query"
    mock_filter = MagicMock()
    mock_filter.by_property = MagicMock(side_effect=_RecordedProperty)
    mock_query_mod.Filter = mock_filter
    mock_weaviate.classes.query = mock_query_mod

    return mock_weaviate


def _install_mock_weaviate() -> tuple[MagicMock, MagicMock]:
    """Patch sys.modules so ``import weaviate`` resolves to our mock.

    Returns (mock_weaviate_module, mock_client).
    """
    mock_weaviate = _make_mock_weaviate_module()
    mock_client = mock_weaviate.connect_to_custom.return_value
    mock_client.collections.get.return_value = _collection()

    modules = {
        "weaviate": mock_weaviate,
        "weaviate.auth": mock_weaviate.auth,
        "weaviate.classes": mock_weaviate.classes,
        "weaviate.classes.config": mock_weaviate.classes.config,
        "weaviate.classes.tenants": mock_weaviate.classes.tenants,
        "weaviate.classes.query": mock_weaviate.classes.query,
    }
    for name, mod in modules.items():
        sys.modules[name] = mod

    return mock_weaviate, mock_client


def _cleanup_weaviate_modules() -> None:
    """Close the client cache, then evict it, the backend and every ``weaviate*`` module.

    The cache is process-global: without ``close_all()`` first, a client cached
    under ``localhost:8080`` by one test is handed to the next, whose mock then
    records no connect. Evicting ``client`` too makes the next import build a
    fresh dict against the fresh mock.
    """
    client_key = "akgentic.tool.vector_store.client"
    loaded = sys.modules.get(client_key)
    if loaded is not None:
        loaded.close_all()
    to_remove = [k for k in sys.modules if k.startswith("weaviate")]
    for k in to_remove:
        del sys.modules[k]
    # Also force-reload our modules so they pick up the mock state
    for key in (client_key, "akgentic.tool.vector_store.backends.weaviate"):
        sys.modules.pop(key, None)


def _make_entry(
    ref_id: str = "e1",
    ref_type: str = "entity",
    text: str = "hello",
    vector: list[float] | None = None,
) -> MagicMock:
    """Return a mock VectorEntry, with no ``scope``, as a ``VectorEntry`` defaults to."""
    entry = MagicMock()
    entry.ref_id = ref_id
    entry.ref_type = ref_type
    entry.text = text
    entry.vector = vector if vector is not None else [0.1, 0.2, 0.3]
    entry.scope = None
    return entry


def _set_class_multi_tenant(mock_client: MagicMock, *, enabled: bool) -> None:
    """Give the existing class a real ``multi_tenancy_config.enabled`` bool."""
    config = mock_client.collections.get.return_value.config.get.return_value
    config.multi_tenancy_config.enabled = enabled


def _collection() -> MagicMock:
    """A collection whose ``with_tenant`` handle is itself, so one fake serves both.

    Every bind caches ``base.with_tenant(tenant)``, and operations run on that
    handle; without this, a fake wired on the base would never be reached.
    """
    collection = MagicMock()
    collection.with_tenant.return_value = collection
    return collection


def _wire_batch(collection: MagicMock) -> MagicMock:
    """Wire a batch context manager onto *collection* and return the batch."""
    batch = MagicMock()
    collection.batch.dynamic.return_value.__enter__ = MagicMock(return_value=batch)
    collection.batch.dynamic.return_value.__exit__ = MagicMock(return_value=False)
    collection.batch.failed_objects = []
    return batch


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


_EVICTED_PACKAGE_MODULES = (
    "akgentic.tool.vector_store.client",
    "akgentic.tool.vector_store.backends.weaviate",
)


@pytest.fixture(autouse=True)
def _clean_modules() -> Any:
    """Evict the weaviate modules around each test, then put the originals back.

    Each test needs a fresh import of the backend against its own mock client, so the
    modules are evicted before and after it. Putting the evicted originals back — the
    ``sys.modules`` entries, their parent-package attributes, and the registry's
    ``weaviate`` spec, which the fresh import replaced — keeps the eviction from leaking:
    without it, every later test would see the package root's ``WeaviateBackend`` differ
    from the class the registry builds, and an identity check would depend on file order.
    """
    from akgentic.tool.vector_store.registry import get_backend_spec, register_backend

    saved = {
        key: module
        for key, module in sys.modules.items()
        if key.startswith("weaviate") or key in _EVICTED_PACKAGE_MODULES
    }
    saved_spec = get_backend_spec("weaviate")
    _cleanup_weaviate_modules()
    yield
    _cleanup_weaviate_modules()
    sys.modules.update(saved)
    for key in _EVICTED_PACKAGE_MODULES:
        parent, _, child = key.rpartition(".")
        if key in saved and parent in sys.modules:
            setattr(sys.modules[parent], child, saved[key])
    register_backend(saved_spec, replace=True)


# ---------------------------------------------------------------------------
# Test: create_collection (AC1, AC3)
# ---------------------------------------------------------------------------


class TestCreateCollection:
    """AC1, AC3: VectorStoreService compliance and idempotent creation."""

    def test_creates_collection_with_correct_config(self) -> None:
        """Collection created with one self-provided named vector, not the deprecated vectorizer."""
        mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        config = VectorStoreParam(dimension=384)
        backend.create_collection("test_col", config)

        mock_client.collections.create.assert_called_once()
        call_kwargs = mock_client.collections.create.call_args.kwargs
        assert call_kwargs["name"] == "test_col"
        mock_weaviate.classes.config.Configure.Vectors.self_provided.assert_called_once_with()
        assert call_kwargs["vector_config"] == "self_provided_vectors"
        assert "vectorizer_config" not in call_kwargs

    def test_idempotent_second_call(self) -> None:
        """Second call with same name is a no-op."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        config = VectorStoreParam(dimension=384)
        backend.create_collection("test_col", config)

        # Now simulate exists=True, on the multi-tenant class the first call created
        mock_client.collections.exists.return_value = True
        _set_class_multi_tenant(mock_client, enabled=True)
        mock_client.collections.create.reset_mock()
        backend.create_collection("test_col", config)

        mock_client.collections.create.assert_not_called()


# ---------------------------------------------------------------------------
# Test: an existing class's tenancy mode is checked at bind
# ---------------------------------------------------------------------------


def _existing_class(*, enabled: bool) -> tuple[MagicMock, MagicMock]:
    """Return (client, collection) for a class that exists with the given tenancy mode."""
    _mock_weaviate, mock_client = _install_mock_weaviate()
    mock_client.collections.exists.return_value = True
    mock_collection = _collection()
    mock_client.collections.get.return_value = mock_collection
    _set_class_multi_tenant(mock_client, enabled=enabled)
    return mock_client, mock_collection


def _backend_and_param(
    mock_client: MagicMock, *, tenant: str | None, team_id: str | None = None
) -> tuple[WeaviateBackend, VectorStoreParam]:
    """Build a backend and the param naming *tenant* (or none) to bind it with."""
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    return WeaviateBackend(client=mock_client, team_id=team_id), VectorStoreParam(tenant=tenant)


def _bind(
    mock_client: MagicMock, *, tenant: str | None, team_id: str | None = None
) -> WeaviateBackend:
    """Build a backend and bind ``col1`` with a card naming *tenant* (or none)."""
    backend, param = _backend_and_param(mock_client, tenant=tenant, team_id=team_id)
    backend.create_collection("col1", param)
    return backend


def _assert_unbound(backend: WeaviateBackend, mock_collection: MagicMock) -> None:
    """A refused collection is recorded nowhere, and a write to it never reaches a batch."""
    assert "col1" not in backend._collection_tenants
    assert not backend._collection_handles
    with pytest.raises(ValueError, match="Collection 'col1' does not exist"):
        backend.add("col1", [_make_entry()])
    mock_collection.batch.dynamic.assert_not_called()


class TestExistingClassTenancyIsChecked:
    """An existing multi-tenant class binds under the card's tenant; a plain one is refused."""

    def test_a_multi_tenant_class_and_a_tenant_agree(self) -> None:
        mock_client, mock_collection = _existing_class(enabled=True)

        backend = _bind(mock_client, tenant="acme")

        assert backend._collection_handles["col1"] is mock_collection
        assert backend._collection_tenants["col1"] == "acme"
        mock_collection.tenants.create.assert_called_once_with(["Tenant(acme)"])
        # One handle for the read, the provisioning and the cache, never two.
        mock_client.collections.get.assert_called_once_with("col1")
        mock_collection.with_tenant.assert_called_once_with("acme")
        mock_client.collections.create.assert_not_called()

    def test_a_multi_tenant_class_binds_a_caller_without_a_tenant_under_default(self) -> None:
        from akgentic.tool.vector_store.protocol import row_object_id

        mock_client, mock_collection = _existing_class(enabled=True)
        batch = _wire_batch(mock_collection)
        # The tenant may already exist: the provisioning failure is swallowed.
        mock_collection.tenants.create.side_effect = RuntimeError("tenant already exists")

        backend = _bind(mock_client, tenant=None, team_id="team-42")

        assert "col1" in backend._collection_handles
        assert backend._collection_tenants["col1"] == "default"
        mock_collection.tenants.create.assert_called_once_with(["Tenant(default)"])

        backend.add("col1", [_make_entry(ref_id="r1")])

        mock_collection.with_tenant.assert_called_once_with("default")
        assert batch.add_object.call_args.kwargs["uuid"] == row_object_id(
            "col1", "team-42", "default", "r1"
        )

    def test_two_tenants_coexist_on_one_class(self) -> None:
        """A tenant-less card and a named one share a class, each in its own partition."""
        mock_client, mock_collection = _existing_class(enabled=True)
        handles = {tenant: _collection() for tenant in ("default", "acme")}
        batches = {tenant: _wire_batch(handle) for tenant, handle in handles.items()}
        mock_collection.with_tenant.side_effect = handles.__getitem__

        tenantless = _bind(mock_client, tenant=None, team_id="team-42")
        acme = _bind(mock_client, tenant="acme", team_id="team-42")
        tenantless.add("col1", [_make_entry(ref_id="r1")])
        acme.add("col1", [_make_entry(ref_id="r1")])

        [default_call] = batches["default"].add_object.call_args_list
        [acme_call] = batches["acme"].add_object.call_args_list
        assert default_call.kwargs["uuid"] != acme_call.kwargs["uuid"]

    @pytest.mark.parametrize("tenant", [None, "acme"])
    def test_a_plain_class_is_refused_whatever_the_card_says(self, tenant: str | None) -> None:
        mock_client, mock_collection = _existing_class(enabled=False)
        backend, param = _backend_and_param(mock_client, tenant=tenant)

        with pytest.raises(ValueError) as refused:
            backend.create_collection("col1", param)

        message = str(refused.value)
        assert "'col1'" in message
        assert "plain (not multi-tenant)" in message
        assert "delete the class so that it is recreated multi-tenant" in message
        assert "rebuilt" in message
        # The 64-1 advice to align the card's tenant is withdrawn.
        assert "to match every other card that writes this class" not in message
        assert "set `tenant`" not in message
        assert "remove `tenant`" not in message
        mock_collection.tenants.create.assert_not_called()
        _assert_unbound(backend, mock_collection)

    def test_a_new_class_makes_no_config_read(self) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = mock_client.collections.get.return_value

        backend = _bind(mock_client, tenant="acme")

        mock_client.collections.create.assert_called_once()
        mock_collection.config.get.assert_not_called()
        assert "col1" in backend._collection_handles
        assert backend._collection_tenants["col1"] == "acme"

    def test_a_new_class_is_multi_tenant_for_a_tenant_less_card(self) -> None:
        mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        backend = _bind(mock_client, tenant=None)

        mock_weaviate.classes.config.Configure.multi_tenancy.assert_called_once_with(enabled=True)
        create_kwargs = mock_client.collections.create.call_args.kwargs
        assert create_kwargs["multi_tenancy_config"] == "multi_tenancy_config"
        tenants = mock_client.collections.get.return_value.tenants
        tenants.create.assert_called_once_with(["Tenant(default)"])
        assert backend._collection_tenants["col1"] == "default"


# ---------------------------------------------------------------------------
# Test: add (AC4)
# ---------------------------------------------------------------------------


class TestAdd:
    """AC4: add stores VectorEntry records with pre-populated vectors."""

    def test_add_entries_with_batch(self) -> None:
        """Entries are added via batch.dynamic() context manager."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection
        mock_batch = MagicMock()
        mock_collection.batch.dynamic.return_value.__enter__ = MagicMock(return_value=mock_batch)
        mock_collection.batch.dynamic.return_value.__exit__ = MagicMock(return_value=False)
        mock_collection.batch.failed_objects = []

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam())

        entry = _make_entry(ref_id="r1", text="test text", vector=[0.1, 0.2])
        backend.add("col1", [entry])

        mock_batch.add_object.assert_called_once()
        call_kwargs = mock_batch.add_object.call_args[1]
        assert call_kwargs["properties"]["ref_id"] == "r1"
        assert call_kwargs["vector"] == [0.1, 0.2]
        # A backend built without a team_id still writes the property, empty.
        assert call_kwargs["properties"]["team_id"] == ""

    def test_add_raises_on_unknown_collection(self) -> None:
        """add raises ValueError for non-existent collection."""
        _mock_weaviate, mock_client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        backend = WeaviateBackend(client=mock_client)
        entry = _make_entry()

        with pytest.raises(ValueError, match="does not exist"):
            backend.add("nonexistent", [entry])

    def test_add_raises_when_the_batch_reports_failed_objects(self) -> None:
        """The client collects a rejected object instead of raising; add raises for it."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)
        mock_collection = mock_client.collections.get.return_value
        mock_collection.batch.failed_objects = [
            MagicMock(message="tenant not found"),
            MagicMock(message="x"),
        ]

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam())

        with pytest.raises(RuntimeError) as failed:
            backend.add("col1", [_make_entry(ref_id="r1"), _make_entry(ref_id="r2")])

        message = str(failed.value)
        assert "2 of 2" in message
        assert "'col1'" in message
        assert "tenant not found" in message
        assert mock_batch.add_object.call_count == 2

    def test_add_returns_when_the_batch_reports_none(self) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam())

        assert backend.add("col1", [_make_entry(ref_id="r1")]) is None
        mock_batch.add_object.assert_called_once()


# ---------------------------------------------------------------------------
# Test: remove (AC5)
# ---------------------------------------------------------------------------


class TestRemove:
    """AC5: remove deletes entries by ref_id filter."""

    def test_remove_by_ref_ids(self) -> None:
        """delete_many is called once, with a membership leg on the given ref_ids."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        backend.remove("col1", ["id1", "id2"])

        mock_collection.data.delete_many.assert_called_once()
        where = mock_collection.data.delete_many.call_args[1]["where"]
        assert ("ref_id", "contains_any", ["id1", "id2"]) in _legs(where)

    def test_remove_is_scoped_to_the_backends_team(self) -> None:
        """delete_many carries the conjunction: the ref_ids AND the owning team."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        backend.remove("col1", ["id1", "id2"])

        where = mock_collection.data.delete_many.call_args[1]["where"]
        assert _legs(where) == [
            ("ref_id", "contains_any", ["id1", "id2"]),
            ("team_id", "equal", "team-42"),
        ]

    def test_remove_raises_on_unknown_collection(self) -> None:
        """remove raises ValueError for non-existent collection."""
        _mock_weaviate, mock_client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        backend = WeaviateBackend(client=mock_client)
        with pytest.raises(ValueError, match="does not exist"):
            backend.remove("nonexistent", ["id1"])


# ---------------------------------------------------------------------------
# Test: search (AC6)
# ---------------------------------------------------------------------------


class TestSearch:
    """AC6: search performs cosine similarity search."""

    def test_search_returns_search_result(self) -> None:
        """near_vector query returns correctly-mapped SearchResult."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        # Mock search result objects
        mock_obj = MagicMock()
        mock_obj.properties = {"ref_type": "entity", "ref_id": "r1", "text": "hello"}
        mock_obj.metadata.distance = 0.2
        mock_result = MagicMock()
        mock_result.objects = [mock_obj]
        mock_collection.query.near_vector.return_value = mock_result

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        result = backend.search("col1", [0.1, 0.2, 0.3], top_k=5)

        assert len(result.hits) == 1
        assert result.hits[0].ref_id == "r1"
        assert result.hits[0].score == pytest.approx(0.8)
        mock_collection.query.near_vector.assert_called_once()

    def test_search_clamps_negative_scores(self) -> None:
        """Scores are clamped to [0, 1] when distance > 1.0."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        mock_obj = MagicMock()
        mock_obj.properties = {"ref_type": "entity", "ref_id": "r1", "text": "hello"}
        mock_obj.metadata.distance = 1.5  # distance > 1 => would produce negative score
        mock_result = MagicMock()
        mock_result.objects = [mock_obj]
        mock_collection.query.near_vector.return_value = mock_result

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        result = backend.search("col1", [0.1, 0.2], top_k=5)

        assert result.hits[0].score == 0.0

    def test_search_is_scoped_to_the_backends_team(self) -> None:
        """near_vector carries the team predicate, so the cluster applies it before limit."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection
        mock_collection.query.near_vector.return_value = MagicMock(objects=[])

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        backend.search("col1", [0.1, 0.2], top_k=5)

        filters = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(filters) == [("team_id", "equal", "team-42")]

    def test_search_raises_on_unknown_collection(self) -> None:
        """search raises ValueError for non-existent collection."""
        _mock_weaviate, mock_client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        backend = WeaviateBackend(client=mock_client)
        with pytest.raises(ValueError, match="does not exist"):
            backend.search("nonexistent", [0.1], top_k=5)


# ---------------------------------------------------------------------------
# Test: Multi-tenancy (AC7)
# ---------------------------------------------------------------------------


class TestMultiTenancy:
    """AC7: the card's tenant is provisioned and every operation runs under it."""

    def test_collection_created_with_multi_tenancy(self) -> None:
        """A card naming a tenant creates the class multi-tenant and provisions that tenant."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_col = mock_client.collections.get.return_value

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam(dimension=384, tenant="workspace-99"))

        create_kwargs = mock_client.collections.create.call_args[1]
        assert create_kwargs["multi_tenancy_config"] == "multi_tenancy_config"
        mock_col.tenants.create.assert_called_once_with(["Tenant(workspace-99)"])

    def test_operations_scoped_to_tenant(self) -> None:
        """add writes through the handle ``with_tenant()`` returned for the card's tenant."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_col = MagicMock()
        mock_tenant_col = MagicMock()
        mock_col.with_tenant.return_value = mock_tenant_col
        mock_client.collections.get.return_value = mock_col
        mock_batch = _wire_batch(mock_tenant_col)

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam(tenant="workspace-99"))
        backend.add("col1", [_make_entry()])

        mock_col.with_tenant.assert_called_once_with("workspace-99")
        mock_batch.add_object.assert_called_once()


# ---------------------------------------------------------------------------
# Test: team_id metadata
# ---------------------------------------------------------------------------


def _batch_for(mock_client: MagicMock) -> MagicMock:
    """Wire a batch context manager onto the client's collection and return the batch."""
    return _wire_batch(mock_client.collections.get.return_value)


class TestTeamIdMetadata:
    """Every stored object carries the owning team's id, so a team-scoped query finds it."""

    def test_schema_declares_team_id_property(self) -> None:
        """create_collection declares team_id alongside ref_type/ref_id/text."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())

        properties = mock_client.collections.create.call_args[1]["properties"]
        assert {p["name"] for p in properties} == {
            "ref_type",
            "ref_id",
            "text",
            "team_id",
            "scope",
            "path",
            "ordinal",
        }

    def test_add_stamps_team_id_on_every_object(self) -> None:
        """Each batched object carries the backend's team_id."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam())
        backend.add("col1", [_make_entry(ref_id="r1"), _make_entry(ref_id="r2")])

        assert mock_batch.add_object.call_count == 2
        for call in mock_batch.add_object.call_args_list:
            assert call[1]["properties"]["team_id"] == "team-42"

    def test_team_id_is_independent_of_tenant(self) -> None:
        """A card naming a tenant still stamps the backend's team_id, not the tenant."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="team-42")
        backend.create_collection("col1", VectorStoreParam(tenant="workspace-99"))
        backend.add("col1", [_make_entry()])

        assert mock_batch.add_object.call_args[1]["properties"]["team_id"] == "team-42"


class TestProtocolCarriesNoTeam:
    """The isolation boundary lives in the backend, so no caller can omit it."""

    def test_protocol_search_and_remove_take_no_team_argument(self) -> None:
        """VectorStoreService takes no team; the boundary stays inside the backend.

        The scope and path predicates added for workspace retrieval, and the
        optional ``query`` refinement, are ordinary query arguments and narrow
        *within* a team — they are deliberately not the team leg, which no caller
        may pass and none may omit.
        """
        from akgentic.tool.vector_store.protocol import VectorStoreService

        search = inspect.signature(VectorStoreService.search)
        remove = inspect.signature(VectorStoreService.remove)

        assert list(search.parameters) == [
            "self",
            "collection",
            "query_vector",
            "top_k",
            "scope",
            "path_prefix",
            "query",
        ]
        assert list(remove.parameters) == [
            "self",
            "collection",
            "ref_ids",
            "scope",
            "path_prefix",
        ]
        assert not any("team" in name for name in search.parameters)
        assert not any("team" in name for name in remove.parameters)


class TestTeamlessBackendCannotQuery:
    """A backend that does not know its team refuses to query, rather than guessing one.

    Filtering on ``""`` would not be a safe default: ``""`` is a real value in the
    data — ``add`` stamps it for a writer with no team — so a team-less query would
    silently answer *as* the unattributed team, an identity the caller never claimed.
    """

    def test_search_and_remove_refuse_without_a_team(self) -> None:
        """Both query paths raise rather than filtering on the empty team."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection
        mock_collection.query.near_vector.return_value = MagicMock(objects=[])

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)  # no team_id
        backend.create_collection("col1", VectorStoreParam())

        with pytest.raises(ValueError, match="without a team_id"):
            backend.search("col1", [0.1, 0.2], top_k=5)
        with pytest.raises(ValueError, match="without a team_id"):
            backend.remove("col1", ["id1"])

        mock_collection.query.near_vector.assert_not_called()
        mock_collection.data.delete_many.assert_not_called()

    def test_an_empty_string_team_is_refused_too(self) -> None:
        """`team_id=""` is not an identity; it must not slip past the guard."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client, team_id="")
        backend.create_collection("col1", VectorStoreParam())

        with pytest.raises(ValueError, match="without a team_id"):
            backend.search("col1", [0.1], top_k=5)


# ---------------------------------------------------------------------------
# The backend takes a client and never connects (AC 9, AC 13)
# ---------------------------------------------------------------------------


class TestBackendTakesAClient:
    """The constructor takes a ``WeaviateClient``; the connection is not its business."""

    def test_construction_does_not_connect(self) -> None:
        """A backend built with a client opens nothing of its own."""
        mock_weaviate, mock_client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        backend = WeaviateBackend(client=mock_client, team_id="team-42")

        mock_weaviate.connect_to_custom.assert_not_called()
        assert backend._client is mock_client

    def test_url_and_api_key_left_the_signature(self) -> None:
        """The constructor is (client, team_id) and nothing else: the tenant is the card's."""
        _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        params = inspect.signature(WeaviateBackend.__init__).parameters
        assert list(params) == ["self", "client", "team_id"]

    def test_the_backend_has_no_close(self) -> None:
        """It does not own the connection, so it cannot close it under the other consumers."""
        _mock_weaviate, mock_client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

        backend = WeaviateBackend(client=mock_client)

        assert not hasattr(backend, "close")
        mock_client.close.assert_not_called()


# ---------------------------------------------------------------------------
# Two backends, one client, separate bookkeeping (AC 10)
# ---------------------------------------------------------------------------


def _config() -> VectorStoreConfig:
    """Return a ``VectorStoreConfig`` for the factory."""
    from akgentic.tool.vector_store.actor import VS_ACTOR_NAME, VS_ACTOR_ROLE
    from akgentic.tool.vector_store.protocol import VectorStoreConfig

    return VectorStoreConfig(name=VS_ACTOR_NAME, role=VS_ACTOR_ROLE)


def _two_backends_for_one_cluster() -> tuple[Any, Any]:
    """Build backends for teams ``a`` and ``b`` through the registry factory."""
    from akgentic.tool.vector_store.backends.weaviate import _make_weaviate_backend
    from akgentic.tool.vector_store.registry import BackendContext

    config = _config()
    first = _make_weaviate_backend(BackendContext(config=config, team_id="team-a"))
    second = _make_weaviate_backend(BackendContext(config=config, team_id="team-b"))
    return first, second


class TestTwoBackendsShareOneClient:
    """One cluster, one client, and each backend keeps its own created-collections cache."""

    def test_the_client_is_the_same_object(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both factory calls resolve the exported cluster to one connect."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        mock_weaviate, mock_client = _install_mock_weaviate()

        first, second = _two_backends_for_one_cluster()

        assert first._client is mock_client
        assert second._client is mock_client
        mock_weaviate.connect_to_custom.assert_called_once()
        assert (first._team_id, second._team_id) == ("team-a", "team-b")

    def test_bookkeeping_is_per_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Creating through one backend does not mark the collection created on the other."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.protocol import VectorStoreParam

        first, second = _two_backends_for_one_cluster()
        first.create_collection("col1", VectorStoreParam())

        assert first._collection_handles is not second._collection_handles
        assert first._collection_tenants is not second._collection_tenants
        assert "col1" in first._collection_handles
        assert "col1" not in second._collection_handles
        with pytest.raises(ValueError, match="does not exist"):
            second.add("col1", [_make_entry()])

    def test_the_second_backend_records_an_existing_collection_locally(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cost of separate bookkeeping is one existence check, not a second create."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://localhost:8080")
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.protocol import VectorStoreParam

        first, second = _two_backends_for_one_cluster()
        first.create_collection("col1", VectorStoreParam())
        mock_client.collections.create.assert_called_once()

        mock_client.collections.exists.return_value = True
        _set_class_multi_tenant(mock_client, enabled=True)
        mock_client.collections.create.reset_mock()
        second.create_collection("col1", VectorStoreParam())

        mock_client.collections.create.assert_not_called()
        assert "col1" in second._collection_handles


# ---------------------------------------------------------------------------
# The factory reads the environment only, then hands the pair to get_client (AC 11)
# ---------------------------------------------------------------------------


def _config_carrying_the_removed_connection_keys() -> VectorStoreConfig:
    """A ``VectorStoreConfig`` validated from a record that still names a cluster.

    ``weaviate_url`` and ``weaviate_api_key`` are not fields any more, so validation drops
    them. The record is what a hand-built or stored config might still carry.
    """
    from akgentic.tool.vector_store.protocol import VectorStoreConfig

    return VectorStoreConfig.model_validate(
        {
            "name": "#VectorStore",
            "role": "ToolActor",
            "weaviate_url": "http://from-config:8080",
            "weaviate_api_key": "config-key",
        }
    )


class TestFactoryResolution:
    """The environment is the only source; ValueError when it names no cluster."""

    def test_a_config_carrying_connection_keys_does_not_outrank_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exported pair goes to get_client, whatever the config record carried."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://from-env:8080")
        monkeypatch.setenv(WEAVIATE_API_KEY_ENV, "env-key")
        _install_mock_weaviate()

        import akgentic.tool.vector_store.backends.weaviate as weaviate_module
        from akgentic.tool.vector_store.registry import BackendContext

        config = _config_carrying_the_removed_connection_keys()
        with patch.object(weaviate_module, "_weaviate_client") as get_client:
            backend = weaviate_module._make_weaviate_backend(
                BackendContext(config=config, team_id="team-42")
            )

        get_client.assert_called_once_with("http://from-env:8080", "env-key")
        assert backend._client is get_client.return_value
        assert backend._team_id == "team-42"

    def test_a_config_carrying_connection_keys_is_no_cluster_without_the_environment(
        self,
    ) -> None:
        """With nothing exported, a URL on the config record does not build a backend."""
        _install_mock_weaviate()

        import akgentic.tool.vector_store.backends.weaviate as weaviate_module
        from akgentic.tool.vector_store.registry import BackendContext

        config = _config_carrying_the_removed_connection_keys()
        with (
            patch.object(weaviate_module, "_weaviate_client") as get_client,
            pytest.raises(ValueError, match=WEAVIATE_URL_ENV),
        ):
            weaviate_module._make_weaviate_backend(BackendContext(config=config))

        get_client.assert_not_called()

    def test_the_environment_is_the_only_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A config carrying no connection settings resolves the exported cluster."""
        monkeypatch.setenv(WEAVIATE_URL_ENV, "http://from-env:8080")
        monkeypatch.setenv(WEAVIATE_API_KEY_ENV, "env-key")
        _install_mock_weaviate()

        import akgentic.tool.vector_store.backends.weaviate as weaviate_module
        from akgentic.tool.vector_store.registry import BackendContext

        with patch.object(weaviate_module, "_weaviate_client") as get_client:
            weaviate_module._make_weaviate_backend(BackendContext(config=_config()))

        get_client.assert_called_once_with("http://from-env:8080", "env-key")

    def test_no_url_anywhere_is_a_value_error(self) -> None:
        """The environment names no cluster: raise before touching the cache."""
        _install_mock_weaviate()

        import akgentic.tool.vector_store.backends.weaviate as weaviate_module
        from akgentic.tool.vector_store.registry import BackendContext

        with (
            patch.object(weaviate_module, "_weaviate_client") as get_client,
            pytest.raises(ValueError, match=WEAVIATE_URL_ENV),
        ):
            weaviate_module._make_weaviate_backend(BackendContext(config=_config()))

        get_client.assert_not_called()


# ---------------------------------------------------------------------------
# add() opens a fresh batch context per call and stores none (AC 12)
# ---------------------------------------------------------------------------


def _recording_batch_contexts(
    mock_client: MagicMock, enter_delay: float = 0.0
) -> tuple[MagicMock, list[MagicMock]]:
    """Make ``batch.dynamic()`` mint a new context per call and record each one."""
    contexts: list[MagicMock] = []

    def dynamic() -> MagicMock:
        context = MagicMock(name="batch-context")
        batch = MagicMock(name="batch")

        def enter() -> MagicMock:
            time.sleep(enter_delay)
            return batch

        context.__enter__ = MagicMock(side_effect=enter)
        context.__exit__ = MagicMock(return_value=False)
        contexts.append(context)
        return context

    mock_collection = mock_client.collections.get.return_value
    mock_collection.batch.dynamic.side_effect = dynamic
    mock_collection.batch.failed_objects = []
    return mock_collection, contexts


class TestBatchContextPerCall:
    """Invariant 1 of the thread-safety answer: a batch context never escapes ``add()``."""

    def test_two_adds_open_two_contexts_and_store_none(self) -> None:
        """Each add opens its own context and leaves it before returning.

        The **handle** is reused across the two adds (see the handle-cache specs);
        the **batch context** is not, and that is the invariant this pins.
        """
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection, contexts = _recording_batch_contexts(mock_client)

        backend = _scoped_backend(mock_client)
        backend.add("col1", [_make_entry(ref_id="r1")])
        backend.add("col1", [_make_entry(ref_id="r2")])

        assert mock_collection.batch.dynamic.call_count == 2
        assert len(contexts) == 2
        assert contexts[0] is not contexts[1]
        for context in contexts:
            context.__enter__.assert_called_once()
            context.__exit__.assert_called_once()

        # No batch object survives the call: what the backend holds is the
        # client and its cached handles, never a batch.
        assert not any(context is value for value in vars(backend).values() for context in contexts)

    def test_concurrent_adds_each_enter_their_own_context(self) -> None:
        """Two threads inside add() at once hold two distinct contexts, never one."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        _mock_collection, contexts = _recording_batch_contexts(mock_client, enter_delay=0.05)

        backend = _scoped_backend(mock_client)
        barrier = threading.Barrier(2)

        def worker(ref_id: str) -> None:
            barrier.wait()
            backend.add("col1", [_make_entry(ref_id=ref_id)])

        threads = [threading.Thread(target=worker, args=(ref_id,)) for ref_id in ("r1", "r2")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        assert len(contexts) == 2
        assert contexts[0] is not contexts[1]
        for context in contexts:
            context.__enter__.assert_called_once()
            context.__exit__.assert_called_once()


# ---------------------------------------------------------------------------
# scope / path / ordinal — the second predicate dimension
# ---------------------------------------------------------------------------


def _entry_with(
    ref_id: str = "e1",
    scope: str | None = None,
    path: str | None = None,
    ordinal: int | None = None,
) -> MagicMock:
    """Return a mock VectorEntry carrying the workspace metadata dimension."""
    entry = _make_entry(ref_id=ref_id)
    entry.scope = scope
    entry.path = path
    entry.ordinal = ordinal
    return entry


def _scoped_backend(mock_client: MagicMock) -> Any:
    """Build a team-scoped backend with ``col1`` already created."""
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    backend = WeaviateBackend(client=mock_client, team_id="team-42")
    backend.create_collection("col1", VectorStoreParam())
    return backend


class TestScopeSchemaAndStamping:
    """The schema carries the three properties; add stamps only what is set."""

    def test_schema_declares_scope_path_and_ordinal(self) -> None:
        """create_collection declares the three new properties with their data types."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        _scoped_backend(mock_client)

        properties = mock_client.collections.create.call_args[1]["properties"]
        by_name = {p["name"]: p["data_type"] for p in properties}
        assert by_name["scope"] == "TEXT"
        assert by_name["path"] == "TEXT"
        assert by_name["ordinal"] == "INT"

    def test_add_stamps_the_three_when_set(self) -> None:
        """A workspace chunk writes scope, path and ordinal."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        backend = _scoped_backend(mock_client)
        backend.add("col1", [_entry_with(scope="ws-1", path="docs/report.md", ordinal=3)])

        props = mock_batch.add_object.call_args[1]["properties"]
        assert props["scope"] == "ws-1"
        assert props["path"] == "docs/report.md"
        assert props["ordinal"] == 3

    def test_add_omits_the_three_when_unset(self) -> None:
        """A planning or knowledge-graph entry writes exactly what it always wrote.

        A Weaviate class created before a property exists never gains it, so stamping
        a default here would ask the cluster to auto-extend the live ``Planning`` and
        ``Knowledge_graph`` schemas.
        """
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        backend = _scoped_backend(mock_client)
        backend.add("col1", [_entry_with()])

        props = mock_batch.add_object.call_args[1]["properties"]
        assert set(props) == {"ref_type", "ref_id", "text", "team_id"}

    def test_add_stamps_each_field_independently(self) -> None:
        """Setting only ``scope`` writes only ``scope``."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_batch = _batch_for(mock_client)

        backend = _scoped_backend(mock_client)
        backend.add("col1", [_entry_with(scope="ws-1")])

        props = mock_batch.add_object.call_args[1]["properties"]
        assert props["scope"] == "ws-1"
        assert "path" not in props
        assert "ordinal" not in props


class TestScopeAndPathPredicatesReachTheCluster:
    """Both predicates go to the cluster, conjoined with the team leg."""

    def _empty_search_backend(self) -> tuple[Any, MagicMock]:
        """Return (backend, mock_collection) with an empty near_vector result."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection
        mock_collection.query.near_vector.return_value = MagicMock(objects=[])
        return _scoped_backend(mock_client), mock_collection

    def test_search_conjoins_scope_with_the_team_leg(self) -> None:
        """The scope leg is added to the team predicate, never instead of it."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=5, scope="ws-1")

        sent = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [
            ("team_id", "equal", "team-42"),
            ("scope", "equal", "ws-1"),
        ]

    def test_search_path_prefix_is_a_wildcard_leg(self) -> None:
        """path_prefix becomes a like('prefix*') leg on the path property."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=5, path_prefix="docs/")

        sent = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [
            ("team_id", "equal", "team-42"),
            ("path", "like", "docs/*"),
        ]

    def test_search_conjoins_both_predicates(self) -> None:
        """scope and path_prefix are both applied, together with the team leg."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=5, scope="ws-1", path_prefix="docs/")

        sent = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [
            ("team_id", "equal", "team-42"),
            ("scope", "equal", "ws-1"),
            ("path", "like", "docs/*"),
        ]

    def test_predicates_go_as_filters_so_top_k_is_honoured_after_filtering(self) -> None:
        """They travel as ``filters=`` beside ``limit``, so the cluster applies them first."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=7, scope="ws-1")

        kwargs = mock_collection.query.near_vector.call_args[1]
        assert kwargs["limit"] == 7
        assert "filters" in kwargs

    def test_search_without_predicates_sends_only_the_team_leg(self) -> None:
        """The default is exactly the predicate this backend has always applied."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=5)

        sent = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [("team_id", "equal", "team-42")]

    def test_remove_by_scope_is_one_conjoined_delete_many(self) -> None:
        """ref-ids, the team predicate and the scope predicate travel together."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        backend = _scoped_backend(mock_client)
        backend.remove("col1", ["r1", "r2"], scope="ws-1")

        mock_collection.data.delete_many.assert_called_once()
        sent = mock_collection.data.delete_many.call_args[1]["where"]
        assert _legs(sent) == [
            ("ref_id", "contains_any", ["r1", "r2"]),
            ("team_id", "equal", "team-42"),
            ("scope", "equal", "ws-1"),
        ]

    def test_an_empty_path_prefix_sends_the_legs_no_prefix_sends(self) -> None:
        """``""`` filters nothing, so a row without a ``path`` is still matched."""
        backend, mock_collection = self._empty_search_backend()

        backend.search("col1", [0.1, 0.2], top_k=5, scope="ws-1", path_prefix="")
        backend.search("col1", [0.1, 0.2], top_k=5, scope="ws-1")
        backend.remove("col1", ["r1"], scope="ws-1", path_prefix="")
        backend.remove("col1", ["r1"], scope="ws-1")

        searched = [c[1]["filters"] for c in mock_collection.query.near_vector.call_args_list]
        removed = [c[1]["where"] for c in mock_collection.data.delete_many.call_args_list]
        no_prefix = [("team_id", "equal", "team-42"), ("scope", "equal", "ws-1")]
        assert _legs(searched[0]) == _legs(searched[1]) == no_prefix
        assert _legs(removed[0]) == _legs(removed[1])

    def test_remove_without_predicates_is_unchanged(self) -> None:
        """The existing two-leg removal is exactly what it was."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        backend = _scoped_backend(mock_client)
        backend.remove("col1", ["r1"])

        sent = mock_collection.data.delete_many.call_args[1]["where"]
        assert _legs(sent) == [
            ("ref_id", "contains_any", ["r1"]),
            ("team_id", "equal", "team-42"),
        ]

    def test_a_teamless_backend_still_cannot_query_with_a_scope(self) -> None:
        """A scope argument never substitutes for the team leg."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = WeaviateBackend(client=mock_client)
        backend.create_collection("col1", VectorStoreParam())

        with pytest.raises(ValueError, match="without a team_id"):
            backend.search("col1", [0.1], top_k=5, scope="ws-1")


class TestScopeReadBackOntoHits:
    """search reads the three properties back onto the SearchHit when present."""

    def _search_returning(self, properties: dict[str, Any]) -> Any:
        """Run a search against a single object carrying *properties*."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection

        mock_obj = MagicMock()
        mock_obj.properties = properties
        mock_obj.metadata.distance = 0.2
        mock_collection.query.near_vector.return_value = MagicMock(objects=[mock_obj])

        backend = _scoped_backend(mock_client)
        return backend.search("col1", [0.1, 0.2], top_k=5)

    def test_hit_carries_the_three_fields(self) -> None:
        """A workspace chunk comes back with its scope, path and ordinal."""
        result = self._search_returning(
            {
                "ref_type": "chunk",
                "ref_id": "r1",
                "text": "hello",
                "scope": "ws-1",
                "path": "docs/report.md",
                "ordinal": 3,
            }
        )
        hit = result.hits[0]
        assert hit.scope == "ws-1"
        assert hit.path == "docs/report.md"
        assert hit.ordinal == 3

    def test_hit_carries_none_when_the_class_has_no_such_property(self) -> None:
        """A pre-existing Planning object reads back as three Nones, not 'None'."""
        result = self._search_returning({"ref_type": "entity", "ref_id": "r1", "text": "hello"})
        hit = result.hits[0]
        assert hit.scope is None
        assert hit.path is None
        assert hit.ordinal is None


class TestPathPrefixWildcardsAreRefused:
    """A ``path_prefix`` carrying ``*`` or ``?`` never reaches the cluster.

    ``_query_filter`` builds ``like(f"{path_prefix}*")``, and ``*`` and ``?`` are
    both wildcards to ``Like`` with no escape in the v4 filter API — while the
    in-memory backend reads them literally through ``str.startswith``. The same
    query would mean two different things depending on where the collection lives,
    so both backends refuse them with the same sentence (ADR-045 §5). On
    ``remove()`` that is the sharp case: unguarded, a ``*`` widens the deletion
    here and narrows it to nothing there.
    """

    def _backend_and_collection(self) -> tuple[Any, MagicMock]:
        """Return (team-scoped backend, mock collection) with ``col1`` created."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        mock_collection = _collection()
        mock_client.collections.get.return_value = mock_collection
        mock_collection.query.near_vector.return_value = MagicMock(objects=[])
        return _scoped_backend(mock_client), mock_collection

    @pytest.mark.parametrize("prefix", ["docs/*", "docs/?ne.md", "*", "?"])
    def test_search_refuses_a_wildcard_prefix(self, prefix: str) -> None:
        """The refusal happens before ``near_vector`` is called at all."""
        backend, mock_collection = self._backend_and_collection()

        with pytest.raises(ValueError, match="path_prefix cannot contain"):
            backend.search("col1", [0.1, 0.2], top_k=5, path_prefix=prefix)

        mock_collection.query.near_vector.assert_not_called()

    @pytest.mark.parametrize("prefix", ["docs/*", "docs/?ne.md", "*", "?"])
    def test_remove_refuses_a_wildcard_prefix(self, prefix: str) -> None:
        """No ``delete_many`` is issued, so nothing is widened on the cluster."""
        backend, mock_collection = self._backend_and_collection()

        with pytest.raises(ValueError, match="path_prefix cannot contain"):
            backend.remove("col1", ["r1"], path_prefix=prefix)

        mock_collection.data.delete_many.assert_not_called()

    def test_the_message_is_the_one_both_backends_share(self) -> None:
        """Identical wording to the in-memory backend and to the workspace answer."""
        from akgentic.tool.vector_store.protocol import PATH_PREFIX_REJECTED

        backend, _mock_collection = self._backend_and_collection()

        with pytest.raises(ValueError) as excinfo:
            backend.remove("col1", ["r1"], path_prefix="docs/*")
        assert str(excinfo.value) == PATH_PREFIX_REJECTED

    def test_a_clean_prefix_still_builds_its_like_leg(self) -> None:
        """The guard refuses two characters and changes nothing else."""
        backend, mock_collection = self._backend_and_collection()

        backend.search("col1", [0.1, 0.2], top_k=5, path_prefix="docs/")

        sent = mock_collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [
            ("team_id", "equal", "team-42"),
            ("path", "like", "docs/*"),
        ]


# ---------------------------------------------------------------------------
# The connect callable and the dependency guard came back from client.py
# ---------------------------------------------------------------------------


class TestTheConnectCallable:
    """``client.py`` names no vendor; this module owns the keyword set."""

    def test_connects_with_the_pinned_keyword_set(self) -> None:
        """The whole keyword set, including the fixed gRPC port."""
        mock_weaviate, _client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import _connect_weaviate
        from akgentic.tool.vector_store.client import ClusterKey

        _connect_weaviate(ClusterKey.from_url("weaviate", "http://localhost:8080"))

        assert mock_weaviate.connect_to_custom.call_args[1] == {
            "http_host": "localhost",
            "http_port": 8080,
            "http_secure": False,
            "grpc_host": "localhost",
            "grpc_port": 50051,
            "grpc_secure": False,
            "auth_credentials": None,
        }

    def test_https_is_secure_on_both_transports(self) -> None:
        mock_weaviate, _client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import _connect_weaviate
        from akgentic.tool.vector_store.client import ClusterKey

        _connect_weaviate(ClusterKey.from_url("weaviate", "https://my-cluster.weaviate.cloud"))

        kwargs = mock_weaviate.connect_to_custom.call_args[1]
        assert kwargs["http_secure"] is True
        assert kwargs["grpc_secure"] is True
        assert kwargs["http_port"] == 443

    def test_an_api_key_becomes_auth_api_key(self) -> None:
        mock_weaviate, _client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import _connect_weaviate
        from akgentic.tool.vector_store.client import ClusterKey

        _connect_weaviate(ClusterKey.from_url("weaviate", "http://localhost:8080", "test-key"))

        mock_weaviate.auth.AuthApiKey.assert_called_once_with("test-key")
        kwargs = mock_weaviate.connect_to_custom.call_args[1]
        assert kwargs["auth_credentials"] is mock_weaviate.auth.AuthApiKey.return_value

    def test_no_api_key_means_no_auth(self) -> None:
        """An empty key is unauthenticated, not authenticated with ``''``."""
        mock_weaviate, _client = _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import _connect_weaviate
        from akgentic.tool.vector_store.client import ClusterKey

        _connect_weaviate(ClusterKey.from_url("weaviate", "http://localhost:8080", ""))

        assert mock_weaviate.connect_to_custom.call_args[1]["auth_credentials"] is None
        mock_weaviate.auth.AuthApiKey.assert_not_called()

    def test_the_shared_client_is_keyed_on_the_weaviate_backend_name(self) -> None:
        """``_weaviate_client`` builds a ``weaviate``-keyed ClusterKey and caches on it."""
        mock_weaviate, _client = _install_mock_weaviate()

        import akgentic.tool.vector_store.client as client_module
        from akgentic.tool.vector_store.backends.weaviate import _weaviate_client

        first = _weaviate_client("http://localhost:8080", "k")
        second = _weaviate_client("http://LOCALHOST:8080/", "k")

        assert second is first
        assert mock_weaviate.connect_to_custom.call_count == 1
        assert [key.backend for key in client_module._clients] == ["weaviate"]


class TestTheDependencyGuard:
    """``_check_weaviate_dependencies`` and its message live here, beside qdrant's."""

    def test_both_names_resolve_from_this_module(self) -> None:
        from akgentic.tool.vector_store.backends import weaviate as weaviate_module

        assert callable(weaviate_module._check_weaviate_dependencies)
        assert "akgentic-tool[weaviate]" in weaviate_module.WEAVIATE_MISSING_MESSAGE

    def test_import_error_when_weaviate_missing(self) -> None:
        """The connect raises ImportError naming the extra to install."""
        from akgentic.tool.vector_store.backends.weaviate import _connect_weaviate
        from akgentic.tool.vector_store.client import ClusterKey

        with (
            patch.dict(sys.modules, {"weaviate": None}),
            pytest.raises(ImportError, match=r"akgentic-tool\[weaviate\]"),
        ):
            _connect_weaviate(ClusterKey.from_url("weaviate", "http://localhost:8080"))

    def test_client_py_imports_no_vendor_module(self) -> None:
        """The cache is backend-agnostic: it names neither vendor at module scope."""
        import akgentic.tool.vector_store.client as client_module

        assert not hasattr(client_module, "_check_weaviate_dependencies")
        assert not hasattr(client_module, "WEAVIATE_MISSING_MESSAGE")
        assert not hasattr(client_module, "GRPC_PORT")


# ---------------------------------------------------------------------------
# The collection-handle cache
# ---------------------------------------------------------------------------


class TestCollectionHandleCache:
    """One ``Collection`` per bound name: the vendor mints a new one per call.

    The bind fetches the handle and caches it, so the counts below run from
    before the bind: a later operation fetches nothing.
    """

    def test_a_new_class_bind_and_its_adds_fetch_one_handle(self) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        _recording_batch_contexts(mock_client)

        backend = _scoped_backend(mock_client)
        backend.add("col1", [_make_entry(ref_id="r1")])
        backend.add("col1", [_make_entry(ref_id="r2")])

        assert mock_client.collections.get.call_count == 1
        assert set(backend._collection_handles) == {"col1"}

    def test_an_existing_class_bind_and_its_add_fetch_one_handle(self) -> None:
        mock_client, mock_collection = _existing_class(enabled=True)
        _wire_batch(mock_collection)

        backend = _bind(mock_client, tenant=None, team_id="team-42")
        backend.add("col1", [_make_entry(ref_id="r1")])

        assert mock_client.collections.get.call_count == 1
        assert set(backend._collection_handles) == {"col1"}

    def test_a_second_collection_fetches_its_own_handle(self) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        _recording_batch_contexts(mock_client)

        from akgentic.tool.vector_store.protocol import VectorStoreParam

        backend = _scoped_backend(mock_client)
        backend.create_collection("col2", VectorStoreParam())
        backend.add("col1", [_make_entry(ref_id="r1")])
        backend.add("col2", [_make_entry(ref_id="r2")])

        assert mock_client.collections.get.call_count == 2
        assert set(backend._collection_handles) == {"col1", "col2"}

    def test_the_cache_belongs_to_the_instance_not_the_class(self) -> None:
        """One backend instance per actor is the invariant the cache rests on."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False
        _recording_batch_contexts(mock_client)

        first = _scoped_backend(mock_client)
        second = _scoped_backend(mock_client)
        first.add("col1", [_make_entry(ref_id="r1")])
        second.add("col1", [_make_entry(ref_id="r2")])

        assert mock_client.collections.get.call_count == 2
        assert first._collection_handles is not second._collection_handles


# ---------------------------------------------------------------------------
# The team predicate is a per-collection choice
# ---------------------------------------------------------------------------


def _backend_with(
    mock_client: MagicMock, *collections: str, team_id: str | None = "team-42"
) -> WeaviateBackend:
    """Build a backend that has created each named collection.

    ``team_id=None`` builds the team-less kind, as a hand-written script would.
    """
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    backend = WeaviateBackend(client=mock_client, team_id=team_id)
    for name in collections:
        backend.create_collection(name, VectorStoreParam())
    return backend


def _empty_query_client() -> tuple[MagicMock, MagicMock]:
    """Return (client, collection) whose ``near_vector`` yields no objects."""
    _mock_weaviate, mock_client = _install_mock_weaviate()
    mock_client.collections.exists.return_value = False
    mock_collection = mock_client.collections.get.return_value
    mock_collection.query.near_vector.return_value = MagicMock(objects=[])
    return mock_client, mock_collection


class TestTheTeamLegFollowsTheCollection:
    """What was *sent* to the cluster, never what a double chose to return.

    A double returns whatever it was told to return, filter or no filter, so a
    search that yields no foreign hits proves nothing. Every spec here reads the
    recorded conjunction off the call.
    """

    def test_a_team_scoped_search_names_the_team(self) -> None:
        client, collection = _empty_query_client()
        backend = _backend_with(client, "planning")

        backend.search("planning", [0.1, 0.2], top_k=5)

        sent = collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [("team_id", "equal", "team-42")]

    def test_a_shared_search_names_the_scope_and_not_the_team(self) -> None:
        """Two teams over one tree must read the same rows, so no team leg is built."""
        client, collection = _empty_query_client()
        backend = _backend_with(client, "workspace_chunks")

        backend.search("workspace_chunks", [0.1, 0.2], top_k=5, scope="u/t")

        sent = collection.query.near_vector.call_args[1]["filters"]
        assert _legs(sent) == [("scope", "equal", "u/t")]
        assert not any(leg[0] == "team_id" for leg in _legs(sent))

    def test_a_shared_search_still_conjoins_a_path_prefix(self) -> None:
        client, collection = _empty_query_client()
        backend = _backend_with(client, "workspace_chunks")

        backend.search("workspace_chunks", [0.1], top_k=5, scope="u/t", path_prefix="docs/")

        assert _legs(collection.query.near_vector.call_args[1]["filters"]) == [
            ("scope", "equal", "u/t"),
            ("path", "like", "docs/*"),
        ]

    def test_a_team_scoped_removal_names_the_team(self) -> None:
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        collection = _collection()
        client.collections.get.return_value = collection
        backend = _backend_with(client, "planning")

        backend.remove("planning", ["r1"])

        assert _legs(collection.data.delete_many.call_args[1]["where"]) == [
            ("ref_id", "contains_any", ["r1"]),
            ("team_id", "equal", "team-42"),
        ]

    def test_a_shared_removal_names_ref_id_and_scope_and_not_the_team(self) -> None:
        """The ref-id leg is still required: ids collide across scopes."""
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        collection = _collection()
        client.collections.get.return_value = collection
        backend = _backend_with(client, "workspace_chunks")

        backend.remove("workspace_chunks", ["r1", "r2"], scope="u/t")

        legs = _legs(collection.data.delete_many.call_args[1]["where"])
        assert legs == [
            ("ref_id", "contains_any", ["r1", "r2"]),
            ("scope", "equal", "u/t"),
        ]
        assert not any(leg[0] == "team_id" for leg in legs)


class TestATeamlessBackendAndTheSharedCollection:
    """A backend that does not know its team can query the shared collection only.

    On a shared collection there is no identity to invent, because the boundary is
    the scope — so ``_team_filter``'s refusal is simply never reached. On a
    team-scoped one it still bites, unchanged.
    """

    def test_it_can_search_the_shared_collection(self) -> None:
        client, collection = _empty_query_client()
        backend = _backend_with(client, "workspace_chunks", team_id=None)

        backend.search("workspace_chunks", [0.1], top_k=5, scope="u/t")

        assert _legs(collection.query.near_vector.call_args[1]["filters"]) == [
            ("scope", "equal", "u/t")
        ]

    def test_it_can_remove_from_the_shared_collection(self) -> None:
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        collection = _collection()
        client.collections.get.return_value = collection
        backend = _backend_with(client, "workspace_chunks", team_id=None)

        backend.remove("workspace_chunks", ["r1"], scope="u/t")

        assert _legs(collection.data.delete_many.call_args[1]["where"]) == [
            ("ref_id", "contains_any", ["r1"]),
            ("scope", "equal", "u/t"),
        ]

    def test_it_still_cannot_search_a_team_scoped_collection(self) -> None:
        client, collection = _empty_query_client()
        backend = _backend_with(client, "planning", team_id=None)

        with pytest.raises(ValueError, match="without a team_id"):
            backend.search("planning", [0.1], top_k=5)
        collection.query.near_vector.assert_not_called()

    def test_it_still_cannot_remove_from_a_team_scoped_collection(self) -> None:
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        collection = _collection()
        client.collections.get.return_value = collection
        backend = _backend_with(client, "planning", team_id=None)

        with pytest.raises(ValueError, match="without a team_id"):
            backend.remove("planning", ["r1"])
        collection.data.delete_many.assert_not_called()


class TestASharedCollectionRefusesAnUnscopedQuery:
    """Scope is the shared collection's only boundary, so it is mandatory.

    A caller that forgets it would otherwise read or delete every workspace's
    chunks on the cluster — a strictly worse version of the bug the team predicate
    was added to fix.
    """

    def test_search_refuses_before_reaching_the_cluster(self) -> None:
        client, collection = _empty_query_client()
        backend = _backend_with(client, "workspace_chunks")

        with pytest.raises(ValueError, match="workspace_chunks") as excinfo:
            backend.search("workspace_chunks", [0.1], top_k=3)

        assert "scope" in str(excinfo.value)
        collection.query.near_vector.assert_not_called()

    def test_remove_refuses_before_reaching_the_cluster(self) -> None:
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        collection = _collection()
        client.collections.get.return_value = collection
        backend = _backend_with(client, "workspace_chunks")

        with pytest.raises(ValueError, match="workspace_chunks"):
            backend.remove("workspace_chunks", ["a"])

        collection.data.delete_many.assert_not_called()

    def test_a_team_scoped_collection_is_unaffected(self) -> None:
        """It keeps its team predicate, so an unscoped query is still a bounded one."""
        client, collection = _empty_query_client()
        backend = _backend_with(client, "planning")

        backend.search("planning", [0.1], top_k=3)

        collection.query.near_vector.assert_called_once()


class TestEveryObjectHasAStableUuid:
    """``add`` names each object by the shared derivation, so a re-add replaces it.

    weaviate-client 4.16.2 replaces an object whose uuid already exists and mints
    a fresh UUIDv4 when none is given, so the ``uuid`` keyword *is* the object's
    identity. On a team-scoped collection the team is inside it, and so is the
    tenant the object is actually written to: ``default`` for a card that names none.
    """

    def test_two_teams_writing_one_ref_id_to_planning_pass_two_uuids(self) -> None:
        from akgentic.tool.vector_store.protocol import stable_object_id

        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        batch = _batch_for(client)
        first = _backend_with(client, "planning", team_id="team-a")
        second = _backend_with(client, "planning", team_id="team-b")

        first.add("planning", [_make_entry(ref_id="3")])
        second.add("planning", [_make_entry(ref_id="3")])

        uuids = [call.kwargs["uuid"] for call in batch.add_object.call_args_list]
        assert uuids == [
            stable_object_id("team-a", "default", "3"),
            stable_object_id("team-b", "default", "3"),
        ]
        assert uuids[0] != uuids[1]

    def test_two_teams_writing_one_ref_id_to_the_shared_collection_pass_one_uuid(self) -> None:
        """The falsifier for the workspace's shared collection, beside its opposite above.

        Two teams pointed at one tree index the same chunk, and the chunk id is
        already derived from the *tree* — so a team inside the object id would
        mint a second point for it and every search would return the chunk twice.
        The rule is per collection, which is why the two specs differ only in the
        collection name.
        """
        from akgentic.tool.vector_store.protocol import stable_object_id
        from akgentic.tool.workspace.documents.models import RAG_COLLECTION

        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        batch = _batch_for(client)
        first = _backend_with(client, RAG_COLLECTION, team_id="team-a")
        second = _backend_with(client, RAG_COLLECTION, team_id="team-b")

        first.add(RAG_COLLECTION, [_make_entry(ref_id="3")])
        second.add(RAG_COLLECTION, [_make_entry(ref_id="3")])

        uuids = [call.kwargs["uuid"] for call in batch.add_object.call_args_list]
        expected = stable_object_id(None, "default", "3")
        assert uuids == [expected, expected]
        # The team is still *stamped* — only the identity drops it, so a
        # team-scoped filter still finds the row.
        teams = [call.kwargs["properties"]["team_id"] for call in batch.add_object.call_args_list]
        assert teams == ["team-a", "team-b"]

    def test_the_uuid_names_the_tenant_the_object_is_written_to(self) -> None:
        from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
        from akgentic.tool.vector_store.protocol import VectorStoreParam, stable_object_id

        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        batch = _batch_for(client)
        backend = WeaviateBackend(client=client, team_id="team-a")
        backend.create_collection("planning", VectorStoreParam(tenant="tenant-1"))

        backend.add("planning", [_make_entry(ref_id="3")])

        [call] = batch.add_object.call_args_list
        assert call.kwargs["uuid"] == stable_object_id("team-a", "tenant-1", "3")

    def test_a_re_add_by_one_backend_passes_the_same_uuid(self) -> None:
        _mock_weaviate, client = _install_mock_weaviate()
        client.collections.exists.return_value = False
        batch = _batch_for(client)
        backend = _backend_with(client, "planning", team_id="team-a")

        backend.add("planning", [_make_entry(ref_id="3")])
        backend.add("planning", [_make_entry(ref_id="3")])

        first, second = batch.add_object.call_args_list
        assert first.kwargs["uuid"] == second.kwargs["uuid"]


# ---------------------------------------------------------------------------
# keyword_search — BM25 on ``text``, under the filter search sends
# ---------------------------------------------------------------------------


def _bm25_client() -> tuple[MagicMock, MagicMock]:
    """Return (client, collection) whose ``near_vector`` and ``bm25`` yield no objects."""
    mock_client, mock_collection = _empty_query_client()
    mock_collection.query.bm25.return_value = MagicMock(objects=[])
    return mock_client, mock_collection


def _bm25_object(ref_id: str, score: float | None) -> MagicMock:
    obj = MagicMock()
    obj.properties = {
        "ref_type": "chunk",
        "ref_id": ref_id,
        "text": f"payment {ref_id}",
        "scope": "u/t",
        "path": f"docs/{ref_id}.md",
        "ordinal": 4,
    }
    obj.metadata.score = score
    return obj


class TestKeywordSearch:
    """What was *sent*: the filter, the property and the limit of the BM25 query.

    That BM25 answers at all on a class ``create_collection`` made is a fact about
    the server, proved in ``test_weaviate_integration.py``.
    """

    @pytest.mark.parametrize(
        ("collection_name", "expected"),
        [
            (
                "planning",
                [
                    ("team_id", "equal", "team-42"),
                    ("scope", "equal", "u/t"),
                    ("path", "like", "docs/*"),
                ],
            ),
            ("workspace_chunks", [("scope", "equal", "u/t"), ("path", "like", "docs/*")]),
        ],
        ids=["team-scoped", "shared"],
    )
    def test_the_bm25_filter_is_the_one_search_sends(
        self, collection_name: str, expected: list[tuple[str, str, Any]]
    ) -> None:
        """The isolation-parity spec: the BM25 ``filters=`` equals ``near_vector``'s.

        The team leg is asserted positively on the team-scoped case and absent on
        the shared one, so both sides being equally wrong cannot pass.
        """
        client, collection = _bm25_client()
        backend = _backend_with(client, collection_name)

        backend.search(collection_name, [0.1], top_k=5, scope="u/t", path_prefix="docs/")
        backend.keyword_search(collection_name, "payment", 5, scope="u/t", path_prefix="docs/")

        sent = _legs(collection.query.bm25.call_args[1]["filters"])
        assert sent == _legs(collection.query.near_vector.call_args[1]["filters"])
        assert sent == expected

    def test_bm25_searches_the_text_property_only(self) -> None:
        client, collection = _bm25_client()
        backend = _backend_with(client, "planning")

        backend.keyword_search("planning", "payment terms", 7)

        kwargs = collection.query.bm25.call_args[1]
        assert kwargs["query"] == "payment terms"
        assert kwargs["query_properties"] == ["text"]
        assert kwargs["limit"] == 7
        sys.modules["weaviate.classes.query"].MetadataQuery.assert_any_call(score=True)

    def test_a_bm25_score_is_carried_and_a_missing_one_is_one(self) -> None:
        client, collection = _bm25_client()
        collection.query.bm25.return_value = MagicMock(
            objects=[_bm25_object("scored", 2.5), _bm25_object("unscored", None)]
        )
        backend = _backend_with(client, "planning")

        hits = backend.keyword_search("planning", "payment", 5).hits

        assert [(hit.ref_id, hit.score) for hit in hits] == [("scored", 2.5), ("unscored", 1.0)]
        assert (hits[0].text, hits[0].scope, hits[0].path, hits[0].ordinal) == (
            "payment scored",
            "u/t",
            "docs/scored.md",
            4,
        )

    def test_a_blank_query_makes_no_call(self) -> None:
        client, collection = _bm25_client()
        backend = _backend_with(client, "planning")

        result = backend.keyword_search("planning", " \t ", 5)

        assert result.hits == []
        collection.query.bm25.assert_not_called()

    def test_a_teamless_backend_refuses_a_team_scoped_keyword_query(self) -> None:
        client, collection = _bm25_client()
        backend = _backend_with(client, "planning", team_id=None)

        with pytest.raises(ValueError, match="without a team_id"):
            backend.keyword_search("planning", "payment", 5)
        collection.query.bm25.assert_not_called()

    def test_a_shared_collection_refuses_an_unscoped_keyword_query(self) -> None:
        client, collection = _bm25_client()
        backend = _backend_with(client, "workspace_chunks")

        with pytest.raises(ValueError, match="workspace_chunks"):
            backend.keyword_search("workspace_chunks", "payment", 5)
        collection.query.bm25.assert_not_called()

    def test_a_collection_never_bound_raises(self) -> None:
        client, collection = _bm25_client()
        backend = _backend_with(client)

        with pytest.raises(ValueError, match="does not exist"):
            backend.keyword_search("planning", "payment", 5)
        collection.query.bm25.assert_not_called()


# ---------------------------------------------------------------------------
# Filter properties match whole values: the schema
# ---------------------------------------------------------------------------


def _created_properties(mock_client: MagicMock) -> dict[str, dict[str, Any]]:
    """The ``Property`` keyword sets of the one class ``create_collection`` created, by name."""
    properties = mock_client.collections.create.call_args.kwargs["properties"]
    return {prop["name"]: prop for prop in properties}


class TestFilterPropertiesAreDeclaredWithFieldTokenisation:
    """``create_class`` is the one schema, and every filter property is ``field`` in it."""

    def test_exactly_the_five_filter_properties_carry_field(self) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import FILTER_PROPERTIES

        _scoped_backend(mock_client)

        by_name = _created_properties(mock_client)
        assert FILTER_PROPERTIES == ("ref_type", "ref_id", "team_id", "scope", "path")
        field = {name for name, prop in by_name.items() if prop.get("tokenization") == "FIELD"}
        assert field == set(FILTER_PROPERTIES)
        assert {by_name[name]["data_type"] for name in FILTER_PROPERTIES} == {"TEXT"}

    def test_text_and_ordinal_carry_no_tokenization(self) -> None:
        """``text`` keeps the server default keyword search needs; ``ordinal`` is an INT."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        _scoped_backend(mock_client)

        by_name = _created_properties(mock_client)
        assert set(by_name) == {"ref_type", "ref_id", "team_id", "scope", "path", "text", "ordinal"}
        assert by_name["text"] == {"name": "text", "data_type": "TEXT"}
        assert by_name["ordinal"] == {"name": "ordinal", "data_type": "INT"}

    def test_create_collection_creates_through_create_class(self) -> None:
        """The class a bind creates and the one ``create_class`` creates are the same call."""
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = False

        from akgentic.tool.vector_store.backends.weaviate import create_class

        _scoped_backend(mock_client)
        create_class(mock_client, "col2")

        by_bind, by_create_class = mock_client.collections.create.call_args_list
        assert by_create_class.args == ()
        assert by_create_class.kwargs == {**by_bind.kwargs, "name": "col2"}
        assert by_create_class.kwargs["vector_config"] == "self_provided_vectors"
        assert by_create_class.kwargs["multi_tenancy_config"] == "multi_tenancy_config"


# ---------------------------------------------------------------------------
# Filter properties match whole values: a class created by an older version
# ---------------------------------------------------------------------------

_WEAVIATE_LOGGER = "akgentic.tool.vector_store.backends.weaviate"


@dataclass(frozen=True)
class _DeclaredProperty:
    """One property as a class config reads it back: a name and its tokenization."""

    name: str
    tokenization: str | None


@dataclass(frozen=True)
class _Declared:
    """A class config reduced to what ``outdated_filter_properties`` reads."""

    properties: list[_DeclaredProperty]


def _schema(**tokenization: str | None) -> list[_DeclaredProperty]:
    """The declared properties, each name mapped to its tokenization."""
    return [_DeclaredProperty(name, value) for name, value in tokenization.items()]


_OLDER_SCHEMA = _schema(
    ref_type="WORD",
    ref_id="WORD",
    text="WORD",
    team_id="WORD",
    scope="WORD",
    path="WORD",
    ordinal=None,
)
_CURRENT_SCHEMA = _schema(
    ref_type="FIELD",
    ref_id="FIELD",
    team_id="FIELD",
    scope="FIELD",
    path="FIELD",
    text="WORD",
    ordinal=None,
)
_PLANNING_SHAPED_SCHEMA = _schema(ref_type="WORD", ref_id="WORD", text="WORD", team_id="WORD")
_FOREIGN_SCHEMA = _schema(title="WORD", scope="WORD", path="WORD")


def _declare(mock_client: MagicMock, properties: list[_DeclaredProperty]) -> None:
    """Give the existing class's config *properties*."""
    config = mock_client.collections.get.return_value.config.get.return_value
    config.properties = properties


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Every WARNING the backend module logged, as its formatted message."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _WEAVIATE_LOGGER and record.levelno == logging.WARNING
    ]


class TestOutdatedFilterProperties:
    """The one rule the bind warning and the migration command share."""

    @pytest.mark.parametrize(
        ("properties", "expected"),
        [
            (_OLDER_SCHEMA, ("ref_type", "ref_id", "team_id", "scope", "path")),
            (_CURRENT_SCHEMA, ()),
            (_PLANNING_SHAPED_SCHEMA, ("ref_type", "ref_id", "team_id")),
            (
                _schema(ref_type="FIELD", ref_id="FIELD", team_id="FIELD", scope="WORD"),
                ("scope",),
            ),
            (_FOREIGN_SCHEMA, ()),
        ],
        ids=["older", "current", "planning-shaped", "one-property", "not-this-backends"],
    )
    def test_it_names_each_declared_filter_property_not_on_field(
        self, properties: list[_DeclaredProperty], expected: tuple[str, ...]
    ) -> None:
        """A name the class does not declare is not reported, and order is the tuple's."""
        _install_mock_weaviate()

        from akgentic.tool.vector_store.backends.weaviate import outdated_filter_properties

        assert outdated_filter_properties(_Declared(properties)) == expected  # type: ignore[arg-type]


class TestAnOlderClassWarnsAtBind:
    """One WARNING per class per process, naming the command; the bind goes on."""

    def test_two_backends_binding_one_older_class_warn_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_WEAVIATE_LOGGER)
        mock_client, _collection_handle = _existing_class(enabled=True)
        _declare(mock_client, _OLDER_SCHEMA)

        from akgentic.tool.vector_store.backends.weaviate import MIGRATE_COMMAND

        _bind(mock_client, tenant=None, team_id="team-a")
        _bind(mock_client, tenant="acme", team_id="team-b")

        assert MIGRATE_COMMAND == "python -m akgentic.tool.vector_store.backends.weaviate_migrate"
        assert _warnings(caplog) == [
            "Weaviate class 'col1' was created by an older version of this backend. "
            f"Migrate it with: {MIGRATE_COMMAND} --url <cluster-url> --collection col1"
        ]

    def test_each_older_class_warns_once(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.WARNING, logger=_WEAVIATE_LOGGER)
        mock_client, _collection_handle = _existing_class(enabled=True)
        _declare(mock_client, _OLDER_SCHEMA)

        backend = _backend_with(mock_client, "col1", "col2", "col1")

        warned = _warnings(caplog)
        assert len(warned) == 2
        assert "'col1'" in warned[0]
        assert "'col2'" in warned[1]
        assert set(backend._collection_handles) == {"col1", "col2"}

    def test_a_class_whose_filter_properties_are_field_binds_silently(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_WEAVIATE_LOGGER)
        mock_client, _collection_handle = _existing_class(enabled=True)
        _declare(mock_client, _CURRENT_SCHEMA)

        _bind(mock_client, tenant="acme", team_id="team-a")

        assert _warnings(caplog) == []

    def test_an_older_class_still_binds(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.WARNING, logger=_WEAVIATE_LOGGER)
        mock_client, mock_collection = _existing_class(enabled=True)
        _declare(mock_client, _OLDER_SCHEMA)
        batch = _wire_batch(mock_collection)

        backend = _bind(mock_client, tenant="acme", team_id="team-a")
        backend.add("col1", [_make_entry(ref_id="r1")])

        assert len(_warnings(caplog)) == 1
        mock_collection.tenants.create.assert_called_once_with(["Tenant(acme)"])
        assert backend._collection_handles["col1"] is mock_collection
        assert backend._collection_tenants["col1"] == "acme"
        batch.add_object.assert_called_once()

    def test_each_bind_reads_the_config_once(self) -> None:
        mock_client, mock_collection = _existing_class(enabled=True)
        _declare(mock_client, _OLDER_SCHEMA)

        _bind(mock_client, tenant=None, team_id="team-a")
        assert mock_collection.config.get.call_count == 1
        _bind(mock_client, tenant=None, team_id="team-b")
        assert mock_collection.config.get.call_count == 2

    def test_a_plain_older_class_is_refused_before_it_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_WEAVIATE_LOGGER)
        mock_client, _collection_handle = _existing_class(enabled=False)
        _declare(mock_client, _OLDER_SCHEMA)
        backend, param = _backend_and_param(mock_client, tenant=None)

        with pytest.raises(ValueError, match="plain"):
            backend.create_collection("col1", param)

        assert _warnings(caplog) == []


# ---------------------------------------------------------------------------
# Every query runs on the tenant handle the bind cached
# ---------------------------------------------------------------------------


class TestQueriesRunOnTheTenantHandle:
    """A tenant handle distinct from the base, so a query on the wrong one is visible."""

    @pytest.mark.parametrize("existing", [True, False], ids=["existing-class", "new-class"])
    def test_search_keyword_search_and_remove_use_the_tenant_handle(self, existing: bool) -> None:
        _mock_weaviate, mock_client = _install_mock_weaviate()
        mock_client.collections.exists.return_value = existing
        base = MagicMock(name="base")
        tenant_handle = MagicMock(name="tenant-handle")
        base.with_tenant.return_value = tenant_handle
        base.config.get.return_value.multi_tenancy_config.enabled = True
        tenant_handle.query.near_vector.return_value = MagicMock(objects=[])
        tenant_handle.query.bm25.return_value = MagicMock(objects=[])
        mock_client.collections.get.return_value = base

        backend = _bind(mock_client, tenant="acme", team_id="team-42")
        backend.search("col1", [0.1, 0.2], top_k=5)
        backend.keyword_search("col1", "payment", 5)
        backend.remove("col1", ["r1"])

        base.with_tenant.assert_called_once_with("acme")
        tenant_handle.query.near_vector.assert_called_once()
        tenant_handle.query.bm25.assert_called_once()
        tenant_handle.data.delete_many.assert_called_once()
        base.query.near_vector.assert_not_called()
        base.query.bm25.assert_not_called()
        base.data.delete_many.assert_not_called()
