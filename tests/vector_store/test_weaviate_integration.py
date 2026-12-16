"""What only a running Weaviate can prove about the two vector shapes a class may have.

``WeaviateBackend.create_collection`` creates a new class with one self-provided
**named** vector, ``default``. Every class created before that holds the legacy
**unnamed** vector, so a cluster can hold both shapes at once. ``add`` passes a
bare vector and ``search`` names no target vector. Whether the server accepts
that on each shape is a fact about Weaviate, which no mocked spec in
``test_weaviate.py`` can reach. So each shape is created for real here, bound by
a second backend, written, searched and removed, and the hits are asserted.

The filter properties of a class ``create_collection`` makes match whole values, in both
retrieval modes; only the server's own index can show that. A class created by an older version
of this backend is rebuilt in place by ``weaviate_migrate``, and the specs below show, on the
server, that the rebuilt class equals a fresh one and keeps every object id, property and
vector. Every migration spec names its class: the container holds every other spec's classes,
so default discovery is exercised by the unit specs only.

**The image is pinned.** ``1.32.5`` is supported by both clients the project runs:
weaviate-client 4.16.2 (the workspace venv, minimum server 1.23.7) and 4.24.1
(the worker image, minimum server 1.27.0).

**The gate is the one ``tests/sandbox/test_docker_container_integration.py``
uses, for the same reason.** ``integration`` keeps these specs out of a run that
deselects it. Package CI runs ``pytest tests/`` with no ``-m`` filter, so the
``skipif`` on a bounded daemon probe is what protects a runner with no daemon.
GitHub's ``ubuntu-latest`` has one, so these specs do run in package CI. Docker
is driven through ``subprocess``, so no dependency is added. The module timeout
covers the image pull and the readiness wait, which the suite's per-test
default would not.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import warnings
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

    import weaviate

    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend
    from akgentic.tool.vector_store.protocol import VectorStoreParam
    from akgentic.tool.vector_store.vector import VectorEntry

IMAGE = "cr.weaviate.io/semitechnologies/weaviate:1.32.5"
_READY_TIMEOUT_S = 90.0
_PULL_TIMEOUT_S = 480.0


def _daemon_available() -> bool:
    """True when a docker daemon answers, under a bound so a dead socket cannot hang."""
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


_DAEMON = _daemon_available()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _DAEMON, reason="needs a running Docker daemon"),
    pytest.mark.timeout(_PULL_TIMEOUT_S + _READY_TIMEOUT_S + 60),
]


def _docker(*args: str, timeout: float = 60.0) -> str:
    """Run one docker command and return its stdout, raising on failure."""
    done = subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=True
    )
    return done.stdout.strip()


def _host_port(container: str, port: int) -> int:
    """The host port docker published for the container's *port*."""
    mapping = _docker("port", container, f"{port}/tcp").splitlines()[0]
    return int(mapping.rsplit(":", 1)[1])


def _wait_ready(http_port: int) -> None:
    """Poll the readiness endpoint until it answers 200, or fail after the timeout."""
    url = f"http://127.0.0.1:{http_port}/v1/.well-known/ready"
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    pytest.fail(f"Weaviate at {url} was not ready within {_READY_TIMEOUT_S:.0f}s")


@pytest.fixture(scope="module")
def client() -> Iterator[weaviate.WeaviateClient]:
    """A connected client to a fresh Weaviate, whose container is removed afterwards."""
    weaviate = pytest.importorskip("weaviate")
    present = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    if present.returncode != 0:
        _docker("pull", IMAGE, timeout=_PULL_TIMEOUT_S)
    container = _docker(
        "run",
        "-d",
        "-p",
        "127.0.0.1::8080",
        "-p",
        "127.0.0.1::50051",
        "-e",
        "AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true",
        "-e",
        "PERSISTENCE_DATA_PATH=/var/lib/weaviate",
        "-e",
        "DEFAULT_VECTORIZER_MODULE=none",
        "-e",
        "CLUSTER_HOSTNAME=node1",
        IMAGE,
    )
    try:
        http_port = _host_port(container, 8080)
        _wait_ready(http_port)
        connected = weaviate.connect_to_local(
            host="127.0.0.1", port=http_port, grpc_port=_host_port(container, 50051)
        )
        try:
            yield connected
        finally:
            connected.close()
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=60)


def _class_name(shape: str) -> str:
    """A class name no other spec uses, so the specs share the container safely."""
    return f"Shape_{shape}_{uuid.uuid4().hex[:8]}"


def _backend(client: weaviate.WeaviateClient) -> WeaviateBackend:
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

    return WeaviateBackend(client=client, team_id="team-a")


def _create_unnamed_shape(
    client: weaviate.WeaviateClient, name: str, *, multi_tenant: bool
) -> None:
    """Create a class the way ``create_collection`` did before the named vector."""
    from weaviate.classes.config import Configure, DataType, Property

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client.collections.create(
            name=name,
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="ref_type", data_type=DataType.TEXT),
                Property(name="ref_id", data_type=DataType.TEXT),
                Property(name="text", data_type=DataType.TEXT),
                Property(name="team_id", data_type=DataType.TEXT),
            ],
            multi_tenancy_config=Configure.multi_tenancy(enabled=multi_tenant),
        )


def _entry(ref_id: str, vector: list[float]) -> VectorEntry:
    from akgentic.tool.vector_store.vector import VectorEntry

    return VectorEntry(ref_type="entity", ref_id=ref_id, text=f"text {ref_id}", vector=vector)


@pytest.mark.parametrize("shape", ["named", "unnamed"])
def test_add_search_and_remove_work_on_both_vector_shapes(
    client: weaviate.WeaviateClient, shape: str
) -> None:
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    name = _class_name(shape)
    param = VectorStoreParam(dimension=3)
    if shape == "named":
        _backend(client).create_collection(name, param)
    else:
        _create_unnamed_shape(client, name, multi_tenant=True)

    # The spec must reach the shape it names, or it proves nothing about it.
    vectors = client.collections.get(name).config.get().vector_config
    assert (set(vectors or {}) == {"default"}) is (shape == "named")

    backend = _backend(client)
    backend.create_collection(name, param)  # binds the existing class
    backend.add(name, [_entry("near", [1.0, 0.0, 0.0]), _entry("far", [0.0, 1.0, 0.0])])

    hits = backend.search(name, [1.0, 0.1, 0.0], top_k=5).hits
    assert [hit.ref_id for hit in hits] == ["near", "far"]
    assert hits[0].text == "text near"
    assert hits[0].score > hits[1].score

    backend.remove(name, ["near"])
    assert [hit.ref_id for hit in backend.search(name, [1.0, 0.1, 0.0], top_k=5).hits] == ["far"]


def test_a_new_class_is_created_without_the_deprecated_vectorizer_argument(
    client: weaviate.WeaviateClient,
) -> None:
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _backend(client).create_collection(_class_name("fresh"), VectorStoreParam(dimension=3))

    assert not [w for w in caught if "vectorizer_config" in str(w.message)]


def test_a_plain_class_is_refused_by_the_real_server(client: weaviate.WeaviateClient) -> None:
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    name = _class_name("plain")
    _create_unnamed_shape(client, name, multi_tenant=False)
    backend = _backend(client)

    with pytest.raises(ValueError, match=r"plain \(not multi-tenant\)"):
        backend.create_collection(name, VectorStoreParam(dimension=3))
    with pytest.raises(ValueError, match="does not exist"):
        backend.add(name, [_entry("r1", [1.0, 0.0, 0.0])])


def _chunk(ref_id: str, text: str, scope: str, path: str) -> VectorEntry:
    """An entry carrying the three properties a keyword query reads or filters on.

    ``_entry`` sets none of ``text`` (beyond a stub), ``scope`` or ``path``, so it
    cannot tell a BM25 query on ``text`` or a scope / prefix leg apart from no
    filter at all.
    """
    from akgentic.tool.vector_store.vector import VectorEntry

    return VectorEntry(
        ref_type="chunk", ref_id=ref_id, text=text, vector=[1.0, 0.0, 0.0], scope=scope, path=path
    )


@pytest.mark.parametrize("shape", ["named", "unnamed"])
def test_bm25_answers_on_a_class_the_current_create_collection_made(
    client: weaviate.WeaviateClient, shape: str
) -> None:
    """BM25 answers on ``text`` with no schema change, on both class shapes a cluster holds.

    ``create_collection`` declares ``text`` with no index flags, so whether a BM25
    query answers at all rests on the server default (``indexSearchable``). Only a
    running server can prove that — for the ``named`` class the **current**
    ``create_collection`` makes, and for the ``unnamed`` class an existing
    deployment already holds. A failure here is a stop condition, not a fix:
    turning on a flag is a schema change, and existing classes would need a
    migration.
    """
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    name = _class_name(f"bm25_{shape}")
    param = VectorStoreParam(dimension=3)
    if shape == "unnamed":
        _create_unnamed_shape(client, name, multi_tenant=True)
    backend = _backend(client)
    backend.create_collection(name, param)
    vectors = client.collections.get(name).config.get().vector_config
    assert (set(vectors or {}) == {"default"}) is (shape == "named")
    backend.add(
        name,
        [
            _chunk("pay-a", "the payment terms are thirty days", "north", "reports/a.md"),
            _chunk("pay-b", "payment terms for the south workspace", "south", "reports/b.md"),
            _chunk("inv-a", "invoice number 4711", "north", "notes/c.md"),
            _chunk("none-a", "nothing relevant here", "north", "reports/d.md"),
        ],
    )

    def ids(query: str, **kwargs: str) -> set[str]:
        return {hit.ref_id for hit in backend.keyword_search(name, query, 10, **kwargs).hits}

    # The south row exists and BM25 finds it, so its absence below is the filter.
    assert ids("payment") == {"pay-a", "pay-b"}
    # A mixed-case term finds its row, and the north scope never returns the south row.
    assert ids("PAYMENT", scope="north") == {"pay-a"}
    # Any one of two terms is enough.
    assert ids("bicycle invoice", scope="north") == {"inv-a"}
    # The prefix filters.
    assert ids("payment invoice", scope="north", path_prefix="reports/") == {"pay-a"}

    hit = backend.keyword_search(name, "payment", 10, scope="north").hits[0]
    assert (hit.text, hit.scope, hit.path) == (
        "the payment terms are thirty days",
        "north",
        "reports/a.md",
    )
    assert hit.score > 0.0


# ---------------------------------------------------------------------------
# Filter properties match whole values, in both retrieval modes
# ---------------------------------------------------------------------------

_BACKEND_LOGGER = "akgentic.tool.vector_store.backends.weaviate"
_LEGACY_SHAPES = ["named", "unnamed"]
_Snapshot = dict[str, dict[str, tuple[dict[str, object], dict[str, object]]]]
_Schema = tuple[dict[str, tuple[str, str | None]], bool, set[str]]


def _param(tenant: str | None = None) -> VectorStoreParam:
    from akgentic.tool.vector_store.protocol import VectorStoreParam

    return VectorStoreParam(dimension=3, tenant=tenant)


def _bound(
    client: weaviate.WeaviateClient, name: str, team: str = "team-a", tenant: str | None = None
) -> WeaviateBackend:
    """A backend for *team*, bound to *name* under *tenant*, creating the class if absent."""
    from akgentic.tool.vector_store.backends.weaviate import WeaviateBackend

    backend = WeaviateBackend(client=client, team_id=team)
    backend.create_collection(name, _param(tenant))
    return backend


def _row(
    ref_id: str,
    *,
    vector: tuple[float, float, float] = (1.0, 0.0, 0.0),
    scope: str | None = None,
    path: str | None = None,
    ordinal: int | None = None,
) -> VectorEntry:
    """A row whose text carries ``payment``, the term every keyword query below asks for."""
    from akgentic.tool.vector_store.vector import VectorEntry

    return VectorEntry(
        ref_type="chunk",
        ref_id=ref_id,
        text=f"payment {ref_id}",
        vector=list(vector),
        scope=scope,
        path=path,
        ordinal=ordinal,
    )


def _found(backend: WeaviateBackend, name: str, **filters: str) -> tuple[set[str], set[str]]:
    """The ref ids a similarity query and a keyword query each return under *filters*."""
    by_vector = backend.search(name, [1.0, 0.0, 0.0], 10, **filters).hits
    by_keyword = backend.keyword_search(name, "payment", 10, **filters).hits
    return {hit.ref_id for hit in by_vector}, {hit.ref_id for hit in by_keyword}


def test_a_scope_filter_matches_the_whole_value(client: weaviate.WeaviateClient) -> None:
    name = _class_name("scope")
    backend = _bound(client, name)
    backend.add(
        name, [_row("leaf", scope="acme/kind/leaf"), _row("old", scope="acme/kind/leaf-old")]
    )

    assert _found(backend, name) == ({"leaf", "old"}, {"leaf", "old"})
    assert _found(backend, name, scope="acme/kind/leaf") == ({"leaf"}, {"leaf"})


def test_a_path_prefix_matches_from_the_start_of_the_value(client: weaviate.WeaviateClient) -> None:
    name = _class_name("path")
    backend = _bound(client, name)
    backend.add(
        name,
        [
            _row("a", scope="north", path="reports/a.md"),
            _row("b", scope="north", path="notes/reports/b.md"),
        ],
    )

    assert _found(backend, name, scope="north") == ({"a", "b"}, {"a", "b"})
    assert _found(backend, name, scope="north", path_prefix="reports/") == ({"a"}, {"a"})


def test_an_empty_path_prefix_filters_nothing(client: weaviate.WeaviateClient) -> None:
    name = _class_name("emptyprefix")
    backend = _bound(client, name)
    backend.add(name, [_row("bare", scope="north"), _row("a", scope="north", path="a.md")])

    assert _found(backend, name, scope="north", path_prefix="") == ({"bare", "a"}, {"bare", "a"})

    backend.remove(name, ["bare"], scope="north", path_prefix="")
    assert _found(backend, name, scope="north") == ({"a"}, {"a"})


def test_a_removal_by_scope_matches_the_whole_value(client: weaviate.WeaviateClient) -> None:
    name = _class_name("removescope")
    backend = _bound(client, name)
    backend.add(
        name, [_row("leaf", scope="acme/kind/leaf"), _row("old", scope="acme/kind/leaf-old")]
    )

    backend.remove(name, ["leaf", "old"], scope="acme/kind/leaf")

    assert _found(backend, name) == ({"old"}, {"old"})


def test_a_removal_by_path_prefix_matches_from_the_start_of_the_value(
    client: weaviate.WeaviateClient,
) -> None:
    name = _class_name("removepath")
    backend = _bound(client, name)
    backend.add(
        name,
        [
            _row("report-a", scope="north", path="reports/a.md"),
            _row("note-b", scope="north", path="notes/reports/b.md"),
        ],
    )

    backend.remove(name, ["report-a", "note-b"], scope="north", path_prefix="reports/")

    assert _found(backend, name, scope="north") == ({"note-b"}, {"note-b"})


def test_a_team_filter_matches_the_whole_value(client: weaviate.WeaviateClient) -> None:
    name = _class_name("team")
    team_a, team_b = _bound(client, name, "team-a"), _bound(client, name, "team-b")
    team_a.add(name, [_row("row-a")])
    team_b.add(name, [_row("row-b")])

    assert _found(team_a, name) == ({"row-a"}, {"row-a"})
    assert _found(team_b, name) == ({"row-b"}, {"row-b"})


def test_each_tenant_reads_only_its_own_rows(client: weaviate.WeaviateClient) -> None:
    name = _class_name("tenant")
    in_default, in_acme = _bound(client, name), _bound(client, name, tenant="acme")
    in_default.add(name, [_row("row-default")])
    in_acme.add(name, [_row("row-acme")])

    assert _found(in_default, name) == ({"row-default"}, {"row-default"})
    assert _found(in_acme, name) == ({"row-acme"}, {"row-acme"})


# ---------------------------------------------------------------------------
# A class created by an older version of this backend
# ---------------------------------------------------------------------------


def _create_older_named_shape(client: weaviate.WeaviateClient, name: str) -> None:
    """Create a class the way an older version of this backend did.

    The named ``default`` vector and the seven properties, none given a tokenisation argument.
    """
    from weaviate.classes.config import Configure, DataType, Property

    text = ("ref_type", "ref_id", "text", "team_id", "scope", "path")
    client.collections.create(
        name=name,
        vector_config=Configure.Vectors.self_provided(),
        properties=[
            *(Property(name=prop, data_type=DataType.TEXT) for prop in text),
            Property(name="ordinal", data_type=DataType.INT),
        ],
        multi_tenancy_config=Configure.multi_tenancy(enabled=True),
    )


def _create_legacy(client: weaviate.WeaviateClient, shape: str, name: str) -> None:
    """Create a class in one of the two shapes an older version of this backend made."""
    if shape == "named":
        _create_older_named_shape(client, name)
    else:
        _create_unnamed_shape(client, name, multi_tenant=True)


def _populate(client: weaviate.WeaviateClient, name: str) -> None:
    """Two tenants, two teams, rows with and without ``scope`` / ``path`` / ``ordinal``."""
    _bound(client, name, "team-a").add(
        name,
        [
            _row(
                "a-1",
                vector=(0.912345678, 0.123456789, 0.234567891),
                scope="acme/kind/leaf",
                path="reports/a.md",
                ordinal=2,
            ),
            _row("a-2", vector=(0.345678912, 0.812345679, 0.101010101)),
        ],
    )
    _bound(client, name, "team-b").add(
        name,
        [
            _row(
                "b-1",
                vector=(0.271828183, 0.414213562, 0.707106781),
                scope="acme/kind/leaf-old",
                path="notes/b.md",
            )
        ],
    )
    _bound(client, name, "team-a", tenant="acme").add(
        name,
        [
            _row(
                "a-3",
                vector=(0.577215665, 0.523598776, 0.161803399),
                scope="acme/kind/leaf",
                ordinal=0,
            ),
            _row("a-4"),
        ],
    )


def _snapshot(client: weaviate.WeaviateClient, name: str) -> _Snapshot:
    """Every object of every active tenant: its id, its properties that are set, its vectors."""
    from weaviate.classes.tenants import TenantActivityStatus

    handle = client.collections.get(name)
    active = [
        tenant
        for tenant, info in handle.tenants.get().items()
        if info.activity_status == TenantActivityStatus.ACTIVE
    ]
    return {
        tenant: {
            str(obj.uuid): (
                {key: value for key, value in obj.properties.items() if value is not None},
                dict(obj.vector),
            )
            for obj in handle.with_tenant(tenant).iterator(include_vector=True)
        }
        for tenant in active
    }


def _schema(client: weaviate.WeaviateClient, name: str) -> _Schema:
    """Each property's data type and tokenisation, multi-tenancy, and the vector names."""
    config = client.collections.get(name).config.get()
    properties = {prop.name: (prop.data_type, prop.tokenization) for prop in config.properties}
    return properties, config.multi_tenancy_config.enabled, set(config.vector_config or {})


def _fresh_schema(client: weaviate.WeaviateClient) -> _Schema:
    """The schema of a class ``create_collection`` makes."""
    name = _class_name("reference")
    _bound(client, name)
    return _schema(client, name)


def _tenant_statuses(client: weaviate.WeaviateClient, name: str) -> dict[str, str]:
    tenants = client.collections.get(name).tenants.get()
    return {tenant: info.activity_status.value for tenant, info in tenants.items()}


def _copy_first(client: weaviate.WeaviateClient, source: str, target: str) -> None:
    """Copy the first object of tenant ``default`` of *source* into *target*, keeping its id."""
    from weaviate.classes.tenants import Tenant

    read = client.collections.get(source).with_tenant("default")
    write = client.collections.get(target)
    write.tenants.create([Tenant(name="default")])
    first = next(iter(read.iterator(include_vector=True)))
    properties = {key: value for key, value in first.properties.items() if value is not None}
    write.with_tenant("default").data.insert(
        properties=properties, uuid=first.uuid, vector={"default": first.vector["default"]}
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _BACKEND_LOGGER and record.levelno == logging.WARNING
    ]


def test_a_class_created_by_an_older_version_warns_once_at_bind(
    client: weaviate.WeaviateClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The bind reads the real server's tokenisation, so a fresh class binds silently."""
    older, fresh = _class_name("older_bind"), _class_name("fresh_bind")
    _create_older_named_shape(client, older)
    _bound(client, fresh)
    caplog.set_level(logging.WARNING, logger=_BACKEND_LOGGER)

    _bound(client, older, "team-a")
    _bound(client, older, "team-b")
    _bound(client, fresh, "team-b")

    command = "python -m akgentic.tool.vector_store.backends.weaviate_migrate"
    assert _warnings(caplog) == [
        f"Weaviate class '{older}' was created by an older version of this backend. "
        f"Migrate it with: {command} --url <cluster-url> --collection {older}"
    ]


@pytest.mark.parametrize("shape", _LEGACY_SHAPES)
def test_a_migrated_class_equals_a_fresh_one_and_keeps_every_object(
    client: weaviate.WeaviateClient,
    shape: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ids, properties and vectors read back identical; the schema is the one a fresh class has."""
    from akgentic.tool.vector_store.backends import weaviate as backend_module
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name(f"migrate_{shape}")
    _create_legacy(client, shape, name)
    _populate(client, name)
    before = _snapshot(client, name)
    assert {tenant: len(objects) for tenant, objects in before.items()} == {"default": 3, "acme": 2}

    assert migrate(client, [name], dry_run=False) == 0

    listed = client.collections.list_all()
    assert name in listed
    assert f"{name}__migrating" not in listed
    assert _snapshot(client, name) == before
    assert _schema(client, name) == _fresh_schema(client)

    monkeypatch.setattr(backend_module, "_warned_classes", set())
    caplog.clear()
    caplog.set_level(logging.WARNING, logger=_BACKEND_LOGGER)
    team_a, team_b = _bound(client, name, "team-a"), _bound(client, name, "team-b")
    assert _warnings(caplog) == []
    assert _found(team_a, name) == ({"a-1", "a-2"}, {"a-1", "a-2"})
    assert _found(team_b, name) == ({"b-1"}, {"b-1"})


@pytest.mark.parametrize("shape", _LEGACY_SHAPES)
def test_an_object_without_a_vector_stops_the_migration(
    client: weaviate.WeaviateClient, shape: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is re-embedded: the command stops, and the class is left exactly as it was."""
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name(f"no_vector_{shape}")
    _create_legacy(client, shape, name)
    _bound(client, name).add(name, [_row("with-vector")])
    # The highest id there is: the copy reads objects in id order, so the object with a
    # vector is copied first and the stop names this one.
    bare = "ffffffff-ffff-4fff-bfff-ffffffffffff"
    client.collections.get(name).with_tenant("default").data.insert(
        properties={"ref_type": "chunk", "ref_id": "bare", "text": "bare", "team_id": "team-a"},
        uuid=bare,
    )
    before = _schema(client, name), _snapshot(client, name)
    assert [vectors for _properties, vectors in before[1]["default"].values()][-1] == {}

    assert migrate(client, [name], dry_run=False) == 1

    err = capsys.readouterr().err
    assert f"object {bare} has no 'default' vector" in err
    assert err.count("has no 'default' vector") == 1
    assert (_schema(client, name), _snapshot(client, name)) == before


def test_a_tenant_that_is_not_active_is_refused_by_name(
    client: weaviate.WeaviateClient, capsys: pytest.CaptureFixture[str]
) -> None:
    from weaviate.classes.tenants import Tenant, TenantActivityStatus

    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("inactive")
    _create_older_named_shape(client, name)
    _bound(client, name).add(name, [_row("r1")])
    client.collections.get(name).tenants.create(
        [Tenant(name="cold", activity_status=TenantActivityStatus.INACTIVE)]
    )
    before = _schema(client, name), _tenant_statuses(client, name), _snapshot(client, name)
    assert before[1] == {"default": "ACTIVE", "cold": "INACTIVE"}

    assert migrate(client, [name], dry_run=False) == 1

    assert "tenant 'cold' is INACTIVE" in capsys.readouterr().err
    after = _schema(client, name), _tenant_statuses(client, name), _snapshot(client, name)
    assert after == before
    assert not client.collections.exists(f"{name}__migrating")


def test_a_copy_without_its_class_is_copied_back(client: weaviate.WeaviateClient) -> None:
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("resume")
    copy = f"{name}__migrating"
    _populate(client, copy)
    before = _snapshot(client, copy)

    assert migrate(client, [name], dry_run=False) == 0

    assert not client.collections.exists(copy)
    assert _snapshot(client, name) == before
    assert _schema(client, name) == _fresh_schema(client)


def test_a_partial_copy_beside_an_older_class_is_redone(client: weaviate.WeaviateClient) -> None:
    from akgentic.tool.vector_store.backends.weaviate import create_class
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("restart")
    copy = f"{name}__migrating"
    _create_older_named_shape(client, name)
    _populate(client, name)
    before = _snapshot(client, name)
    create_class(client, copy)
    _copy_first(client, name, copy)
    assert {tenant: len(objects) for tenant, objects in _snapshot(client, copy).items()} == {
        "default": 1
    }

    assert migrate(client, [name], dry_run=False) == 0

    assert not client.collections.exists(copy)
    assert _snapshot(client, name) == before
    assert _schema(client, name) == _fresh_schema(client)


def test_a_copy_holding_more_objects_its_older_class_lacks_is_kept(
    client: weaviate.WeaviateClient, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only a copy that holds part of the class is dropped; this one is kept, as is the class."""
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("kept")
    copy = f"{name}__migrating"
    _create_older_named_shape(client, name)
    _bound(client, name).add(name, [_row("only")])
    _populate(client, copy)
    before = _schema(client, name), _snapshot(client, name), _snapshot(client, copy)

    assert migrate(client, [name], dry_run=False) == 1

    assert "not a partial copy" in capsys.readouterr().err
    assert (_schema(client, name), _snapshot(client, name), _snapshot(client, copy)) == before


def test_a_copy_holding_fewer_objects_its_older_class_lacks_is_kept(
    client: weaviate.WeaviateClient, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fewer objects is no proof of a partial copy: these two are not the class's."""
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("fewer")
    copy = f"{name}__migrating"
    _create_older_named_shape(client, name)
    _bound(client, name).add(name, [_row("a"), _row("b"), _row("c")])
    _bound(client, copy).add(copy, [_row("d"), _row("e")])
    before = _schema(client, name), _snapshot(client, name), _snapshot(client, copy)

    assert migrate(client, [name], dry_run=False) == 1

    assert "not a partial copy" in capsys.readouterr().err
    assert (_schema(client, name), _snapshot(client, name), _snapshot(client, copy)) == before
    assert {len(objects) for objects in _snapshot(client, copy).values()} == {2}


def test_a_class_that_is_up_to_date_is_left_as_it_is(
    client: weaviate.WeaviateClient, capsys: pytest.CaptureFixture[str]
) -> None:
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("current")
    _populate(client, name)
    before = _schema(client, name), _snapshot(client, name)

    assert migrate(client, [name], dry_run=False) == 0

    assert capsys.readouterr().out == f"{name}: up to date, nothing to do\n"
    assert (_schema(client, name), _snapshot(client, name)) == before
    assert not client.collections.exists(f"{name}__migrating")


def test_a_copy_beside_an_up_to_date_class_is_copied_back_into_it(
    client: weaviate.WeaviateClient,
) -> None:
    from akgentic.tool.vector_store.backends.weaviate import create_class
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("copy_back")
    copy = f"{name}__migrating"
    _populate(client, copy)
    before = _snapshot(client, copy)
    create_class(client, name)
    _copy_first(client, copy, name)

    assert migrate(client, [name], dry_run=False) == 0

    assert not client.collections.exists(copy)
    assert _snapshot(client, name) == before


def test_a_dry_run_changes_nothing(
    client: weaviate.WeaviateClient, capsys: pytest.CaptureFixture[str]
) -> None:
    from akgentic.tool.vector_store.backends.weaviate_migrate import migrate

    name = _class_name("dry_run")
    _create_older_named_shape(client, name)
    _populate(client, name)
    before = _schema(client, name), _snapshot(client, name)

    assert migrate(client, [name], dry_run=True) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"{name}: copy out, recreate, copy back (reads {name})",
        "  tenant 'acme': ACTIVE, 2 object(s)",
        "  tenant 'default': ACTIVE, 3 object(s)",
    ]
    assert (_schema(client, name), _snapshot(client, name)) == before
    assert not client.collections.exists(f"{name}__migrating")
