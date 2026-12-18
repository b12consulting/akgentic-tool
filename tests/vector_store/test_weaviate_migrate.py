"""Unit specs for the Weaviate migration command, against a fake cluster.

What only a running Weaviate can prove (that a migrated class's config equals a fresh one, that
every vector reads back identical, that each resume state ends where it should) is in
``test_weaviate_integration.py``. Here the cluster is a small in-memory fake that records every
write it is asked to make, so a spec can assert that a state makes **zero** writes, or that a
stop never reached a delete. Default discovery is exercised here only: on the shared Docker
container it would reach every other spec's classes.
"""

from __future__ import annotations

import ast
import logging
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
from weaviate.classes.config import Tokenization
from weaviate.classes.tenants import Tenant, TenantActivityStatus
from weaviate.exceptions import WeaviateBaseError

import akgentic.tool.vector_store.backends as backends_package
from akgentic.tool.vector_store.backends import weaviate_migrate
from akgentic.tool.vector_store.backends.weaviate_migrate import (
    Action,
    ClassState,
    MigrationError,
    decide_action,
    migrate,
    select_classes,
)
from akgentic.tool.vector_store.client import ClusterKey

if TYPE_CHECKING:
    from collections.abc import Iterator

    import weaviate
    from weaviate.outputs.config import CollectionConfig

_ACTIVE = TenantActivityStatus.ACTIVE
_SEVEN = ("ref_type", "ref_id", "text", "team_id", "scope", "path", "ordinal")
_FILTER = ("ref_type", "ref_id", "team_id", "scope", "path")
_PLANNING_SHAPED = ("ref_type", "ref_id", "text", "team_id")
"""A class created before ``scope`` and ``path`` existed, as the live ``Planning`` one is."""
_ONE_OF_THE_SIGNATURE = ("ref_id", "title", "scope", "path")
"""A class that is not this backend's: one of the three signature properties."""
_TWO_OF_THE_SIGNATURE = ("ref_type", "ref_id", "text", "scope", "path")
"""A class that is not this backend's either: two of the three, no ``team_id``."""
_VECTOR = [0.123456789, 0.987654321, 0.314159265]
"""Full precision, so a copy that rounds or truncates a vector changes it."""

# ---------------------------------------------------------------------------
# The fake cluster
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeObject:
    uuid: str
    properties: dict[str, object]
    vector: dict[str, object]


@dataclass(frozen=True)
class _FakeProperty:
    name: str
    tokenization: Tokenization | None


@dataclass(frozen=True)
class _FakeMultiTenancy:
    enabled: bool


@dataclass(frozen=True)
class _FakeConfig:
    properties: list[_FakeProperty]
    multi_tenancy_config: _FakeMultiTenancy


@dataclass(frozen=True)
class _FakeTenant:
    activity_status: TenantActivityStatus


@dataclass
class _FakeClass:
    config: _FakeConfig
    tenants: dict[str, TenantActivityStatus] = field(default_factory=dict)
    objects: dict[str, dict[str, _FakeObject]] = field(default_factory=dict)
    count_skew: int = 0


def _config(
    filter_tokenization: Tokenization | None,
    names: tuple[str, ...] = _SEVEN,
    *,
    multi_tenant: bool = True,
) -> _FakeConfig:
    """A class config declaring *names*, each filter property with *filter_tokenization*."""

    def tokenization(name: str) -> Tokenization | None:
        if name in _FILTER:
            return filter_tokenization
        return Tokenization.WORD if name == "text" else None

    return _FakeConfig(
        [_FakeProperty(name, tokenization(name)) for name in names],
        _FakeMultiTenancy(multi_tenant),
    )


_OLDER = _config(Tokenization.WORD)
_CURRENT = _config(Tokenization.FIELD)


class _Cluster:
    """A fake client: classes by stored name, and every write it was asked to make."""

    def __init__(self) -> None:
        self.classes: dict[str, _FakeClass] = {}
        self.writes: list[str] = []
        self.id_reads: list[str] = []
        self.skew_on_create: dict[str, int] = {}
        self.rejecting: set[str] = set()
        self.refusing_create: set[str] = set()
        self.failing_tenant_reads: set[str] = set()
        self.failing_list = False
        self.closed = False
        self.collections = _FakeCollections(self)

    def close(self) -> None:
        self.closed = True

    def add_class(
        self,
        name: str,
        config: _FakeConfig,
        objects: dict[str, list[_FakeObject]] | None = None,
        statuses: dict[str, TenantActivityStatus] | None = None,
    ) -> _FakeClass:
        """Put a class on the cluster without recording a write."""
        cls = _FakeClass(config)
        for tenant, held in (objects if objects is not None else {"default": []}).items():
            cls.tenants[tenant] = (statuses or {}).get(tenant, _ACTIVE)
            cls.objects[tenant] = {obj.uuid: obj for obj in held}
        self.classes[name] = cls
        return cls


class _FakeCollections:
    def __init__(self, cluster: _Cluster) -> None:
        self._cluster = cluster

    def list_all(self, simple: bool = True) -> dict[str, _FakeConfig]:
        assert simple is False, "selection needs each class's properties"
        if self._cluster.failing_list:
            raise WeaviateBaseError("the cluster did not answer the schema read")
        return {name: cls.config for name, cls in self._cluster.classes.items()}

    def get(self, name: str) -> _FakeHandle:
        return _FakeHandle(self._cluster, name)

    def create(
        self, *, name: str, vector_config: object, properties: list[Any], multi_tenancy_config: Any
    ) -> None:
        """Record the create, and build the config from the ``Property`` objects passed."""
        if name in self._cluster.refusing_create:
            raise WeaviateBaseError(f"the cluster refused to create {name}")
        self._cluster.writes.append(f"create {name}")
        assert name not in self._cluster.classes
        config = _FakeConfig(
            [_FakeProperty(prop.name, prop.tokenization) for prop in properties],
            _FakeMultiTenancy(multi_tenancy_config.enabled),
        )
        skew = self._cluster.skew_on_create.get(name, 0)
        self._cluster.classes[name] = _FakeClass(config, count_skew=skew)

    def delete(self, name: str) -> None:
        self._cluster.writes.append(f"delete {name}")
        del self._cluster.classes[name]


class _FakeTenants:
    def __init__(self, cluster: _Cluster, name: str) -> None:
        self._cluster = cluster
        self._name = name

    def get(self) -> dict[str, _FakeTenant]:
        if self._name in self._cluster.failing_tenant_reads:
            raise WeaviateBaseError(f"the cluster did not answer the tenant read of {self._name}")
        cls = self._cluster.classes[self._name]
        return {tenant: _FakeTenant(status) for tenant, status in cls.tenants.items()}

    def create(self, tenants: list[Tenant]) -> None:
        names = sorted(tenant.name for tenant in tenants)
        self._cluster.writes.append(f"tenants.create {self._name} {names}")
        cls = self._cluster.classes[self._name]
        for tenant in tenants:
            cls.tenants[tenant.name] = tenant.activity_status
            cls.objects.setdefault(tenant.name, {})


class _FakeBatch:
    def __init__(self, cluster: _Cluster, name: str, tenant: str | None) -> None:
        self._cluster = cluster
        self._name = name
        self._tenant = tenant
        self.failed_objects: list[SimpleNamespace] = []

    def dynamic(self) -> _FakeBatch:
        self._cluster.writes.append(f"batch {self._name}/{self._tenant}")
        self.failed_objects = []
        return self

    def __enter__(self) -> _FakeBatch:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def add_object(self, *, uuid: str, properties: dict[str, object], vector: Any) -> None:
        if self._name in self._cluster.rejecting:
            self.failed_objects.append(SimpleNamespace(message="property type mismatch"))
            return
        assert self._tenant is not None
        held = self._cluster.classes[self._name].objects[self._tenant]
        held[str(uuid)] = _FakeObject(str(uuid), dict(properties), dict(vector))


class _FakeHandle:
    """A base handle, or a tenanted one once ``with_tenant`` named its tenant."""

    def __init__(self, cluster: _Cluster, name: str, tenant: str | None = None) -> None:
        self._cluster = cluster
        self._tenant = tenant
        self.name = name
        self.tenants = _FakeTenants(cluster, name)
        self.batch = _FakeBatch(cluster, name, tenant)
        self.aggregate = self

    def with_tenant(self, tenant: str) -> _FakeHandle:
        return _FakeHandle(self._cluster, self.name, tenant)

    def iterator(
        self, include_vector: bool = False, return_properties: list[str] | None = None
    ) -> Iterator[_FakeObject]:
        """Every object of the tenant; ``return_properties=[]`` reads ids only, and is recorded."""
        assert self._tenant is not None
        ids_only = return_properties == [] and not include_vector
        if ids_only:
            self._cluster.id_reads.append(f"{self.name}/{self._tenant}")
        for obj in list(self._cluster.classes[self.name].objects[self._tenant].values()):
            read = obj if include_vector else replace(obj, vector={})
            yield replace(read, properties={}) if ids_only else read

    def over_all(self, *, total_count: bool) -> SimpleNamespace:
        assert self._tenant is not None
        cls = self._cluster.classes[self.name]
        return SimpleNamespace(total_count=len(cls.objects[self._tenant]) + cls.count_skew)


def _obj(
    ref_id: str, *, scope: str | None = None, vector: dict[str, object] | None = None
) -> _FakeObject:
    """An object as the cluster reads it back: an absent property is ``None``."""
    return _FakeObject(
        uuid=f"uuid-{ref_id}",
        properties={
            "ref_type": "chunk",
            "ref_id": ref_id,
            "text": f"payment {ref_id}",
            "team_id": "team-a",
            "scope": scope,
            "path": None,
            "ordinal": None,
        },
        vector={"default": list(_VECTOR)} if vector is None else vector,
    )


def _written(obj: _FakeObject) -> _FakeObject:
    """*obj* as the copy writes it: its non-``None`` properties only."""
    kept = {key: value for key, value in obj.properties.items() if value is not None}
    return replace(obj, properties=kept)


def _objects(cluster: _Cluster, name: str) -> dict[str, dict[str, _FakeObject]]:
    return cluster.classes[name].objects


def _run(cluster: _Cluster, names: list[str] | None, *, dry_run: bool = False) -> int:
    """:func:`migrate` against the fake, which stands in for the client it is typed for."""
    return migrate(cast("weaviate.WeaviateClient", cluster), names, dry_run=dry_run)


def _select(configs: dict[str, _FakeConfig], names: list[str] | None) -> list[str]:
    """:func:`select_classes` over fake configs, which stand in for the vendor's."""
    return select_classes(cast("dict[str, CollectionConfig]", configs), names)


# ---------------------------------------------------------------------------
# The state decides the step
# ---------------------------------------------------------------------------


class TestTheStateDecidesTheStep:
    @pytest.mark.parametrize(
        ("exists", "outdated", "copy_exists", "expected"),
        [
            (True, False, False, Action.UP_TO_DATE),
            (True, True, False, Action.MIGRATE),
            (True, True, True, Action.RESTART),
            (False, False, True, Action.RESUME),
            (True, False, True, Action.COPY_BACK),
        ],
    )
    def test_each_state_decides_one_action(
        self, exists: bool, outdated: bool, copy_exists: bool, expected: Action
    ) -> None:
        state = ClassState(name="X", exists=exists, outdated=outdated, copy_exists=copy_exists)
        assert decide_action(state) is expected

    def test_neither_class_existing_is_refused_by_name(self) -> None:
        state = ClassState(name="X", exists=False, outdated=False, copy_exists=False)
        with pytest.raises(MigrationError, match=r"'X' does not exist.*'X__migrating'"):
            decide_action(state)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


class TestSelection:
    def test_named_classes_are_normalised_and_kept_once_in_order(self) -> None:
        """Only the first letter is upper-cased; a capital inside the name is kept."""
        names = ["workspace_chunks", "planning", "Workspace_chunks", "knowledgeGraph"]
        assert select_classes({}, names) == ["Workspace_chunks", "Planning", "KnowledgeGraph"]

    def test_a_named_class_reaches_its_copy_under_the_stored_name(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Workspace_chunks", _OLDER, {"default": [_obj("r1")]})

        assert _run(cluster, ["workspace_chunks"]) == 0
        assert "create Workspace_chunks__migrating" in cluster.writes
        assert set(cluster.classes) == {"Workspace_chunks"}

    def test_discovery_selects_older_classes_and_the_classes_of_copies(self) -> None:
        configs = {
            "Older": _OLDER,
            "Planning": _config(Tokenization.WORD, _PLANNING_SHAPED),
            "Current": _CURRENT,
            "Foreign": _config(Tokenization.WORD, ("title", "scope", "path")),
            "Lonely__migrating": _CURRENT,
            "Pair": _CURRENT,
            "Pair__migrating": _CURRENT,
            "Again": _OLDER,
            "Again__migrating": _CURRENT,
        }
        assert _select(configs, None) == ["Again", "Lonely", "Older", "Pair", "Planning"]
        assert _select(configs, []) == _select(configs, None)

    @pytest.mark.parametrize(
        "names", [_ONE_OF_THE_SIGNATURE, _TWO_OF_THE_SIGNATURE], ids=["one-of", "two-of"]
    )
    def test_a_named_class_that_is_not_this_backends_is_left_as_it_is(
        self, names: tuple[str, ...]
    ) -> None:
        """Whatever the command reports for it, it writes nothing and changes no schema."""
        cluster = _Cluster()
        config = _config(Tokenization.WORD, names)
        held = [_obj("r1")]
        cluster.add_class("Foreign", config, {"default": held})

        _run(cluster, ["Foreign"])

        assert cluster.writes == []
        assert set(cluster.classes) == {"Foreign"}
        assert cluster.classes["Foreign"].config == config
        assert _objects(cluster, "Foreign") == {"default": {obj.uuid: obj for obj in held}}

    def test_a_named_copy_is_refused(self) -> None:
        with pytest.raises(MigrationError, match="copy of 'Planning'"):
            select_classes({}, ["planning__migrating"])

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (_OLDER, True),
            (_CURRENT, False),
            (_config(Tokenization.WORD, _PLANNING_SHAPED), True),
            (_config(Tokenization.FIELD, _PLANNING_SHAPED), False),
            (_config(Tokenization.WORD, ("title", "scope", "path")), False),
            (_config(Tokenization.WORD, _ONE_OF_THE_SIGNATURE), False),
            (_config(Tokenization.WORD, _TWO_OF_THE_SIGNATURE), False),
        ],
        ids=[
            "older",
            "current",
            "planning-shaped",
            "planning-shaped-current",
            "not-this-backends",
            "one-of-the-signature",
            "two-of-the-signature",
        ],
    )
    def test_every_class_that_warns_at_bind_is_selected_by_the_command(
        self,
        config: _FakeConfig,
        expected: bool,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The bind and the command read one predicate, so a class that warns is selected.

        On the multi-tenant schemas listed here the two agree both ways. The converse does
        not hold in general: discovery also selects a plain class, which the bind refuses
        without a warning and the command refuses by name.
        """
        import akgentic.tool.vector_store.backends.weaviate as backend_module
        from akgentic.tool.vector_store.protocol import VectorStoreParam

        monkeypatch.setattr(backend_module, "_warned_classes", set())
        caplog.set_level(logging.WARNING, logger=backend_module.__name__)
        client = MagicMock()
        client.collections.exists.return_value = True
        client.collections.get.return_value.config.get.return_value = config

        backend = backend_module.WeaviateBackend(client=client, team_id="team-a")
        backend.create_collection("Agreement", VectorStoreParam())

        warned = any(
            record.name == backend_module.__name__ and record.levelno == logging.WARNING
            for record in caplog.records
        )
        selected = _select({"Agreement": config}, None) == ["Agreement"]
        assert warned is selected is expected
        assert "Agreement" in backend._collection_handles


# ---------------------------------------------------------------------------
# Refusals: found before anything is written
# ---------------------------------------------------------------------------


class TestRefusals:
    def test_a_named_class_that_exists_under_neither_name_is_refused(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})

        assert _run(cluster, ["older", "missing"]) == 1
        assert "'Missing' does not exist" in capsys.readouterr().err
        assert cluster.writes == []

    @pytest.mark.parametrize("named", [True, False], ids=["named", "discovered"])
    def test_a_plain_class_is_refused_by_name(
        self, named: bool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        cluster.add_class("Plain", _config(Tokenization.WORD, multi_tenant=False))

        code = _run(cluster, ["Older", "Plain"] if named else None)

        assert code == 1
        assert "'Plain' is plain (not multi-tenant)" in capsys.readouterr().err
        assert cluster.writes == []

    def test_tenants_that_are_not_active_are_refused_by_name(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        statuses = {
            "default": _ACTIVE,
            "acme": TenantActivityStatus.INACTIVE,
            "cold": TenantActivityStatus.OFFLOADED,
        }
        objects = {tenant: [_obj(tenant)] for tenant in statuses}
        older = cluster.add_class("Older", _OLDER, objects, statuses)

        assert _run(cluster, ["Older"]) == 1
        err = capsys.readouterr().err
        assert "tenant 'acme' is INACTIVE" in err
        assert "tenant 'cold' is OFFLOADED" in err
        assert "'default'" not in err
        assert cluster.writes == []
        assert older.tenants == statuses

    def test_a_refusal_on_a_later_class_writes_nothing_on_an_earlier_one(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("First", _OLDER, {"default": [_obj("r1")]})
        cluster.add_class(
            "Second",
            _OLDER,
            {"acme": [_obj("r2")]},
            {"acme": TenantActivityStatus.INACTIVE},
        )

        assert _run(cluster, ["First", "Second"]) == 1
        assert cluster.writes == []

    @pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry-run"])
    def test_a_cluster_error_while_planning_stops_naming_the_class_and_writes_nothing(
        self, dry_run: bool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Planned in order, so the class before the failing one is planned and still untouched."""
        cluster = _Cluster()
        cluster.add_class("Alpha", _OLDER, {"default": [_obj("r1")]})
        cluster.add_class("Bravo", _OLDER, {"default": [_obj("r2")]})
        cluster.failing_tenant_reads.add("Bravo")

        assert _run(cluster, ["Alpha", "Bravo"], dry_run=dry_run) == 1

        err = capsys.readouterr().err
        assert "Stopped at class 'Bravo' while planning" in err
        assert "the cluster did not answer the tenant read of Bravo" in err
        assert cluster.writes == []

    def test_a_cluster_error_reading_the_classes_stops_and_writes_nothing(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        cluster.failing_list = True

        assert _run(cluster, None) == 1

        err = capsys.readouterr().err
        assert "Stopped while reading the classes on the cluster" in err
        assert "the cluster did not answer the schema read" in err
        assert cluster.writes == []

    def test_nothing_selected_needs_no_migration(self, capsys: pytest.CaptureFixture[str]) -> None:
        cluster = _Cluster()
        cluster.add_class("Current", _CURRENT, {"default": [_obj("r1")]})

        assert _run(cluster, None) == 0
        assert capsys.readouterr().out == "Nothing needs migrating.\n"
        assert cluster.writes == []


# ---------------------------------------------------------------------------
# The copy: every id, property and vector, and nothing re-embedded
# ---------------------------------------------------------------------------


class TestTheCopy:
    def test_a_migration_keeps_every_id_property_and_vector(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        before = {
            "default": [_obj("r1", scope="acme/kind/leaf"), _obj("r2")],
            "acme": [_obj("r3", scope="acme/kind/leaf-old")],
        }
        cluster.add_class("Older", _OLDER, before)

        assert _run(cluster, ["Older"]) == 0
        assert set(cluster.classes) == {"Older"}
        config = cluster.classes["Older"].config
        assert [(prop.name, prop.tokenization) for prop in config.properties] == [
            *((name, Tokenization.FIELD) for name in _FILTER),
            ("text", None),
            ("ordinal", None),
        ]
        assert config.multi_tenancy_config.enabled
        assert _objects(cluster, "Older") == {
            tenant: {obj.uuid: _written(obj) for obj in held} for tenant, held in before.items()
        }
        assert cluster.writes == [
            "create Older__migrating",
            "tenants.create Older__migrating ['acme', 'default']",
            "batch Older__migrating/acme",
            "batch Older__migrating/default",
            "delete Older",
            "create Older",
            "tenants.create Older ['acme', 'default']",
            "batch Older/acme",
            "batch Older/default",
            "delete Older__migrating",
        ]
        out = capsys.readouterr().out
        assert "Older__migrating: tenant 'default': 2 object(s) copied from Older" in out
        assert out.rstrip().endswith("Older: migrated")

    def test_an_absent_property_stays_absent(self) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})

        _run(cluster, ["Older"])

        written = _objects(cluster, "Older")["default"]["uuid-r1"]
        assert set(written.properties) == {"ref_type", "ref_id", "text", "team_id"}
        assert written.vector == {"default": _VECTOR}

    @pytest.mark.parametrize(
        "vector",
        [{}, {"default": [[0.1, 0.2], [0.3, 0.4]]}, {"other": [0.1, 0.2]}, {"default": []}],
        ids=["none", "multi-vector", "another-name", "empty"],
    )
    def test_an_object_without_a_single_default_vector_stops_before_any_delete(
        self, vector: dict[str, object], capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        held = [_obj("r1"), _obj("r2", vector=vector)]
        cluster.add_class("Older", _OLDER, {"acme": held})

        assert _run(cluster, ["Older"]) == 1
        err = capsys.readouterr().err
        assert "Class 'Older', tenant 'acme': object uuid-r2 has no 'default' vector" in err
        assert not any(write.startswith("delete") for write in cluster.writes)
        assert _objects(cluster, "Older") == {"acme": {obj.uuid: obj for obj in held}}

    def test_a_rejected_write_stops_and_keeps_both_classes(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1"), _obj("r2")]})
        cluster.rejecting.add("Older__migrating")

        assert _run(cluster, ["Older"]) == 1
        err = capsys.readouterr().err
        assert "2 object(s) failed to write to class 'Older__migrating'" in err
        assert "property type mismatch" in err
        assert "'Older__migrating' is kept" in err
        assert set(cluster.classes) == {"Older", "Older__migrating"}
        assert not any(write.startswith("delete") for write in cluster.writes)

    def test_a_count_mismatch_after_copy_out_keeps_both_classes(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        cluster.skew_on_create["Older__migrating"] = 1

        assert _run(cluster, ["Older"]) == 1
        assert "holds 2 object(s) after the copy, and 'Older' holds 1" in capsys.readouterr().err
        assert set(cluster.classes) == {"Older", "Older__migrating"}
        assert not any(write.startswith("delete") for write in cluster.writes)

    def test_a_count_mismatch_after_copy_back_keeps_the_copy(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        cluster.skew_on_create["Older"] = -1

        assert _run(cluster, ["Older"]) == 1
        assert "'Older', tenant 'default' holds 0 object(s)" in capsys.readouterr().err
        assert "Older__migrating" in cluster.classes
        assert "delete Older__migrating" not in cluster.writes

    def test_a_target_with_a_tenant_the_source_lacks_stops(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Pair", _CURRENT, {"default": [], "extra": []})
        cluster.add_class("Pair__migrating", _CURRENT, {"default": [_obj("r1")]})

        assert _run(cluster, ["Pair"]) == 1
        assert "has the tenants ['default', 'extra'] after the copy" in capsys.readouterr().err
        assert "Pair__migrating" in cluster.classes


# ---------------------------------------------------------------------------
# Resumable and idempotent
# ---------------------------------------------------------------------------


class TestResumableAndIdempotent:
    def test_an_up_to_date_class_makes_zero_writes(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Current", _CURRENT, {"default": [_obj("r1")]})

        assert _run(cluster, ["Current"]) == 0
        assert cluster.writes == []
        assert capsys.readouterr().out == "Current: up to date, nothing to do\n"

    def test_a_lone_copy_is_copied_back_into_a_recreated_class(self) -> None:
        cluster = _Cluster()
        held = [_written(_obj("r1")), _written(_obj("r2"))]
        cluster.add_class("Lonely__migrating", _CURRENT, {"default": held})

        assert _run(cluster, ["Lonely"]) == 0
        assert cluster.writes == [
            "create Lonely",
            "tenants.create Lonely ['default']",
            "batch Lonely/default",
            "delete Lonely__migrating",
        ]
        assert _objects(cluster, "Lonely") == {"default": {obj.uuid: obj for obj in held}}

    @pytest.mark.parametrize("copied", [["r1"], ["r1", "r2"]], ids=["strict-subset", "complete"])
    def test_a_copy_holding_only_objects_of_its_older_class_is_dropped_first(
        self, copied: list[str]
    ) -> None:
        """A copy-out that stopped part-way, or just before the delete, is redone from ``X``."""
        cluster = _Cluster()
        held = [_obj("r1"), _obj("r2")]
        cluster.add_class("Older", _OLDER, {"default": held})
        cluster.add_class(
            "Older__migrating", _CURRENT, {"default": [_written(_obj(r)) for r in copied]}
        )

        assert _run(cluster, ["Older"]) == 0
        assert cluster.writes[:2] == ["delete Older__migrating", "create Older__migrating"]
        assert set(cluster.classes) == {"Older"}
        assert _objects(cluster, "Older") == {"default": {obj.uuid: _written(obj) for obj in held}}

    def test_the_restart_reads_ids_of_both_classes_and_nothing_else(self) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1"), _obj("r2")]})
        cluster.add_class("Older__migrating", _CURRENT, {"default": [_written(_obj("r1"))]})

        assert _run(cluster, ["Older"]) == 0
        assert sorted(cluster.id_reads) == ["Older/default", "Older__migrating/default"]

    @pytest.mark.parametrize(
        ("held", "copied", "extra"),
        [
            ({"default": ["r3", "r4"]}, {"default": ["r1"]}, "tenant 'default' holds 1 object(s)"),
            ({"default": ["r3"]}, {"default": ["r1"]}, "tenant 'default' holds 1 object(s)"),
            ({"default": ["r3"]}, {"default": ["r1", "r3"]}, "tenant 'default' holds 1 object(s)"),
            ({"default": ["r3"]}, {"acme": ["r3"]}, "tenant 'acme' holds 1 object(s)"),
        ],
        ids=["disjoint-fewer", "disjoint-as-many", "one-more", "a-tenant-the-class-lacks"],
    )
    def test_a_copy_holding_an_object_its_older_class_lacks_stops_and_keeps_both(
        self,
        held: dict[str, list[str]],
        copied: dict[str, list[str]],
        extra: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Only a copy whose ids are all ``X``'s is dropped, whatever the two counts are."""
        cluster = _Cluster()
        older = {tenant: [_obj(r) for r in refs] for tenant, refs in held.items()}
        copy = {tenant: [_written(_obj(r)) for r in refs] for tenant, refs in copied.items()}
        cluster.add_class("Older", _OLDER, older)
        cluster.add_class("Older__migrating", _CURRENT, copy)

        assert _run(cluster, ["Older"]) == 1

        err = capsys.readouterr().err
        assert f"Class 'Older__migrating', {extra} that 'Older' does not hold" in err
        assert "not a partial copy of 'Older'" in err
        assert cluster.writes == []
        for name, objects in (("Older", older), ("Older__migrating", copy)):
            expected = {tenant: {obj.uuid: obj for obj in objs} for tenant, objs in objects.items()}
            assert _objects(cluster, name) == expected

    @pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry-run"])
    def test_a_tenant_of_the_copy_that_is_not_active_is_refused_before_any_write(
        self, dry_run: bool, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A restart reads the copy's ids, so the copy's tenants are refused like ``X``'s."""
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        cluster.add_class(
            "Older__migrating",
            _CURRENT,
            {"default": [_written(_obj("r1"))], "acme": []},
            {"acme": TenantActivityStatus.INACTIVE},
        )

        assert _run(cluster, ["Older"], dry_run=dry_run) == 1
        assert "Class 'Older__migrating': tenant 'acme' is INACTIVE" in capsys.readouterr().err
        assert cluster.writes == []

    def test_an_error_the_cluster_returns_stops_the_run_and_the_next_run_resumes(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        held = [_obj("r1"), _obj("r2")]
        cluster.add_class("Older", _OLDER, {"default": held})
        cluster.add_class("Later", _OLDER, {"default": [_obj("r3")]})
        cluster.refusing_create.add("Older")

        assert _run(cluster, ["Older", "Later"]) == 1

        err = capsys.readouterr().err
        assert "Stopped at class 'Older': the cluster refused to create Older" in err
        assert "'Older__migrating' is kept" in err
        assert set(cluster.classes) == {"Older__migrating", "Later"}
        written = {"default": {obj.uuid: _written(obj) for obj in held}}
        assert _objects(cluster, "Older__migrating") == written
        assert not any("Later" in write for write in cluster.writes)

        cluster.refusing_create.clear()
        assert _run(cluster, ["Older", "Later"]) == 0
        assert set(cluster.classes) == {"Older", "Later"}
        assert _objects(cluster, "Older") == written

    @pytest.mark.parametrize(
        ("held", "refused"),
        [
            ({"Older": _OLDER}, "Older__migrating"),
            ({"Older": _OLDER, "Older__migrating": _CURRENT}, "Older__migrating"),
        ],
        ids=["migrate", "restart"],
    )
    def test_a_stop_with_no_copy_left_does_not_say_one_is_kept(
        self, held: dict[str, _FakeConfig], refused: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The copy is never created, or a restart dropped it before its create was refused."""
        cluster = _Cluster()
        for name, config in held.items():
            cluster.add_class(name, config, {"default": [_obj("r1")]})
        cluster.refusing_create.add(refused)

        assert _run(cluster, ["Older"]) == 1

        err = capsys.readouterr().err
        assert f"the cluster refused to create {refused}" in err
        assert "is kept" not in err
        assert "Fix the cause and run the command again." in err
        assert set(cluster.classes) == {"Older"}

    def test_a_copy_beside_an_up_to_date_class_is_copied_back_without_a_delete(self) -> None:
        cluster = _Cluster()
        held = [_written(_obj("r1")), _written(_obj("r2"))]
        cluster.add_class("Pair", _CURRENT, {"default": [held[0]]})
        cluster.add_class("Pair__migrating", _CURRENT, {"default": held})

        assert _run(cluster, ["Pair"]) == 0
        assert cluster.writes == ["batch Pair/default", "delete Pair__migrating"]
        assert _objects(cluster, "Pair") == {"default": {obj.uuid: obj for obj in held}}

    def test_the_first_class_that_fails_stops_the_run(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        for name in ("Alpha", "Bravo", "Charlie"):
            cluster.add_class(name, _OLDER, {"default": [_obj(name)]})
        cluster.rejecting.add("Bravo__migrating")

        assert _run(cluster, None) == 1
        assert set(cluster.classes) == {"Alpha", "Bravo", "Bravo__migrating", "Charlie"}
        assert cluster.classes["Alpha"].config == cluster.classes["Bravo__migrating"].config
        assert cluster.classes["Charlie"].config == _OLDER
        assert not any("Charlie" in write for write in cluster.writes)
        assert "Stopped at class 'Bravo'" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The dry run changes nothing
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_it_reports_each_class_and_tenant_and_writes_nothing(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1"), _obj("r2")], "acme": []})
        cluster.add_class("Lonely__migrating", _CURRENT, {"default": [_written(_obj("r3"))]})
        cluster.add_class("Current", _CURRENT, {"default": [_obj("r4")]})

        code = _run(cluster, ["Older", "Lonely", "Current"], dry_run=True)

        assert code == 0
        assert cluster.writes == []
        assert capsys.readouterr().out.splitlines() == [
            "Older: copy out, recreate, copy back (reads Older)",
            "  tenant 'acme': ACTIVE, 0 object(s)",
            "  tenant 'default': ACTIVE, 2 object(s)",
            "Lonely: recreate, copy back (reads Lonely__migrating)",
            "  tenant 'default': ACTIVE, 1 object(s)",
            "Current: up to date, nothing to do",
        ]

    def test_it_returns_the_refusal_a_real_run_would_meet(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cluster = _Cluster()
        cluster.add_class(
            "Older",
            _OLDER,
            {"default": [_obj("r1")], "acme": [_obj("r2")]},
            {"acme": TenantActivityStatus.INACTIVE},
        )

        assert _run(cluster, ["Older"], dry_run=True) == 1
        out, err = capsys.readouterr()
        assert "  tenant 'acme': INACTIVE, count unavailable" in out
        assert "tenant 'acme' is INACTIVE" in err
        assert cluster.writes == []


# ---------------------------------------------------------------------------
# main(): arguments, the key, the connection
# ---------------------------------------------------------------------------

_KEY_VARIABLE = "AKGENTIC_MIGRATE_SPEC_KEY"
_SENTINEL = "Zq7-sentinel-6f1d2c"
_URL = "https://cluster.example:8443"


@pytest.fixture
def connected(monkeypatch: pytest.MonkeyPatch) -> tuple[_Cluster, list[ClusterKey]]:
    """Patch the connect: it records each key and returns one fake cluster."""
    cluster = _Cluster()
    keys: list[ClusterKey] = []

    def connect(key: ClusterKey) -> _Cluster:
        keys.append(key)
        return cluster

    monkeypatch.setattr(weaviate_migrate, "_connect_weaviate", connect)
    return cluster, keys


class TestMain:
    def test_the_key_reaches_the_connect_and_is_never_printed(
        self,
        connected: tuple[_Cluster, list[ClusterKey]],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.DEBUG)
        cluster, keys = connected
        cluster.add_class("Older", _OLDER, {"default": [_obj("r1")]})
        monkeypatch.setenv(_KEY_VARIABLE, _SENTINEL)

        for dry_run in (["--dry-run"], []):
            argv = ["--url", _URL, "--api-key-env", _KEY_VARIABLE, *dry_run]
            assert weaviate_migrate.main(argv) == 0

        out, err = capsys.readouterr()
        assert keys == [ClusterKey.from_url("weaviate", _URL, _SENTINEL)] * 2
        assert "Older: migrated" in out
        printed = out + err + caplog.text
        assert _SENTINEL not in printed
        # nor a masked form of it: no prefix of four characters or more, no 8-character run
        assert not [n for n in range(4, len(_SENTINEL)) if _SENTINEL[:n] in printed]
        windows = {_SENTINEL[i : i + 8] for i in range(len(_SENTINEL) - 7)}
        assert not [window for window in windows if window in printed]
        assert cluster.closed

    def test_no_key_variable_connects_unauthenticated(
        self, connected: tuple[_Cluster, list[ClusterKey]]
    ) -> None:
        _cluster, keys = connected

        assert weaviate_migrate.main(["--url", "http://localhost:8080"]) == 0

        assert [key.api_key for key in keys] == [None]

    @pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
    def test_a_key_variable_unset_or_empty_exits_1_without_connecting(
        self,
        value: str | None,
        connected: tuple[_Cluster, list[ClusterKey]],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _cluster, keys = connected
        if value is None:
            monkeypatch.delenv(_KEY_VARIABLE, raising=False)
        else:
            monkeypatch.setenv(_KEY_VARIABLE, value)

        code = weaviate_migrate.main(["--url", _URL, "--api-key-env", _KEY_VARIABLE])

        assert code == 1
        assert _KEY_VARIABLE in capsys.readouterr().err
        assert keys == []

    def test_the_client_is_closed_when_migrate_raises(
        self, connected: tuple[_Cluster, list[ClusterKey]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cluster, _keys = connected

        def explode(*args: object, **kwargs: object) -> int:
            raise RuntimeError("connection lost")

        monkeypatch.setattr(weaviate_migrate, "migrate", explode)

        with pytest.raises(RuntimeError, match="connection lost"):
            weaviate_migrate.main(["--url", _URL])
        assert cluster.closed

    def test_collection_repeats_and_dry_run_reach_migrate(
        self, connected: tuple[_Cluster, list[ClusterKey]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cluster, _keys = connected
        calls: list[tuple[object, object, bool]] = []

        def record(client: object, collections: object, *, dry_run: bool) -> int:
            calls.append((client, collections, dry_run))
            return 0

        monkeypatch.setattr(weaviate_migrate, "migrate", record)

        argv = ["--url", _URL, "--collection", "a", "--collection", "b", "--dry-run"]
        weaviate_migrate.main(argv)
        weaviate_migrate.main(["--url", _URL])

        assert calls == [(cluster, ["a", "b"], True), (cluster, None, False)]

    @pytest.mark.parametrize(
        "argv",
        [
            ["--url", _URL, "--api-key", "a-key"],
            ["--url", _URL, "--api-key-e", _KEY_VARIABLE],
            ["--collection", "a"],
        ],
        ids=["api-key", "abbreviated-option", "no-url"],
    )
    def test_a_usage_error_keeps_argparse_exit_code_and_never_connects(
        self,
        argv: list[str],
        connected: tuple[_Cluster, list[ClusterKey]],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _cluster, keys = connected

        with pytest.raises(SystemExit) as exited:
            weaviate_migrate.main(argv)

        assert exited.value.code == 2
        assert keys == []


# ---------------------------------------------------------------------------
# The command never embeds: its own imports, pinned
# ---------------------------------------------------------------------------

_ALLOWED_FIRST_PARTY = frozenset(
    {"akgentic.tool.vector_store.backends.weaviate", "akgentic.tool.vector_store.client"}
)


def _allowed(module: str) -> bool:
    """Whether the command may import *module*: stdlib, the client, pydantic, two of ours."""
    root = module.split(".")[0]
    return (
        root in sys.stdlib_module_names
        or root in {"weaviate", "pydantic"}
        or module in _ALLOWED_FIRST_PARTY
    )


def _imports(path: Path) -> list[tuple[str, list[str]]]:
    """Every ``import`` / ``from … import`` in *path*: module level and function-local alike."""
    found: list[tuple[str, list[str]]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend((alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path.name}: {ast.unparse(node)}"
            found.append((node.module or "", [alias.name for alias in node.names]))
    return found


class TestTheCommandNeverEmbeds:
    def test_the_rule_refuses_the_embedding_stack(self) -> None:
        """Guard the guard: what the pin must refuse, it refuses."""
        for module in (
            "pydantic_ai",
            "pydantic_ai.models.openai",
            "openai",
            "numpy",
            "akgentic.tool.vector_store",
            "akgentic.tool.vector_store.embedding_actor",
            "akgentic.tool.vector_store.backends",
        ):
            assert not _allowed(module), module

    def test_every_import_of_the_module_is_allowed(self) -> None:
        imports = _imports(Path(str(weaviate_migrate.__file__)))

        modules = [module for module, _names in imports]
        assert "akgentic.tool.vector_store.backends.weaviate" in modules
        assert "weaviate.classes.tenants" in modules, "the walk missed function-local imports"
        offenders = [module for module in modules if not _allowed(module)]
        assert offenders == [], f"weaviate_migrate imports outside its allow-list: {offenders}"

    def test_the_module_declares_no_schema_of_its_own(self) -> None:
        names = {
            name
            for _module, imported in _imports(Path(str(weaviate_migrate.__file__)))
            for name in imported
        }
        assert "create_class" in names
        assert not names & {"Property", "DataType", "Configure", "Tokenization"}
        tree = ast.parse(Path(str(weaviate_migrate.__file__)).read_text(encoding="utf-8"))
        creates = [
            ast.unparse(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == "create"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "collections"
        ]
        assert creates == [], f"weaviate_migrate creates a class itself: {creates}"

    def test_the_backends_package_does_not_import_the_command(self) -> None:
        imports = _imports(Path(str(backends_package.__file__)))
        assert not any("weaviate_migrate" in module for module, _names in imports)
        assert not any("weaviate_migrate" in name for _module, names in imports for name in names)
