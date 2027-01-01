"""The rules of ``Library``, on a YAML store."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from akgentic.core.utils.serializer import SerializableBaseModel

from akgentic.tool.core.metadata_key import join_metadata_key
from akgentic.tool.library import (
    SHARED_SCOPE,
    Author,
    Caller,
    Library,
    LibraryStore,
    MemoryRecord,
    MetadataValue,
    NameTakenError,
    NotAllowedError,
    Proposal,
    RecordChangedError,
    RecordNotFoundError,
    RuleRefusedError,
    Scope,
    ScopeMatch,
    SkillRecord,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from tests.library.conftest import make_caller, make_memory, make_scope, make_skill

USER = make_caller()
ADMIN = make_caller(admin=True)

SUPPORT_AT_ACME = ScopeMatch(
    scope_ids=["support", "sales"],
    metadata_keys=["customer-acme", "customer-acme__case-42"],
)
AGENT = make_caller(agent="@Helper", match=SUPPORT_AT_ACME)
ADMIN_AGENT = make_caller(agent="@Helper", admin=True, match=SUPPORT_AT_ACME)
CALLERS = {"user": USER, "admin": ADMIN, "agent": AGENT, "admin-agent": ADMIN_AGENT}


class MemoryWithExtraField(MemoryRecord):
    """A record written by a later version of the model."""

    extra_field: str = "default"


class StoreDownError(Exception):
    """What a driver raises."""


class BrittleStore:
    """Passes every call to *store*, and runs ``before[name]`` first, once."""

    def __init__(self, store: LibraryStore) -> None:
        self._store = store
        self.before: dict[str, Callable[[], None]] = {}
        self.calls: list[str] = []

    def fail(self, method: str) -> None:
        def down() -> None:
            raise StoreDownError

        self.before[method] = down

    def __getattr__(self, name: str) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            self.calls.append(name)
            if name in self.before:
                self.before.pop(name)()
            return getattr(self._store, name)(*args, **kwargs)

        return call


@pytest.fixture
def store(tmp_path: Path) -> LibraryStore:
    return YamlLibraryStore(tmp_path / "library")


@pytest.fixture
def library(store: LibraryStore) -> Library:
    return Library(store)


def _versions(store: LibraryStore, record_id: uuid.UUID) -> list[int]:
    return [record.version for record in store.list_versions(record_id)]


# --- The metadata key ---


class Metadata(SerializableBaseModel):
    customer: str = "Père & fils_1-2"
    case: str = "4/2"


def test_the_key_of_a_scope_is_the_one_joined_from_a_team() -> None:
    keys = ["customer", "case"]
    scope = make_scope(customer=Metadata().customer, case=Metadata().case)

    assert scope.metadata_key == join_metadata_key(keys, Metadata(), setting="keys")
    assert Scope().metadata_key == ""


# --- Rights ---


@pytest.mark.parametrize("caller", CALLERS.values(), ids=CALLERS.keys())
def test_own_and_shared_records_are_readable(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    for record in (make_memory(), make_skill(), make_skill(owner=SHARED_SCOPE)):
        store.insert(record)

        assert library.get(record.id, caller) == record


def test_a_user_lists_their_records_and_the_shared_skills(
    library: Library, store: LibraryStore
) -> None:
    hidden = make_memory("b", deleted_at=datetime.now(UTC))
    memories = [make_memory("a", scope=make_scope("support", customer="acme")), hidden]
    skills = [make_skill(scope=make_scope(customer="acme")), make_skill(owner=SHARED_SCOPE)]
    for record in (*memories, *skills, make_memory(owner="bob"), make_skill(owner="bob")):
        store.insert(record)

    assert {memory.id for memory in library.list_memories("alice")} == {m.id for m in memories}
    assert {skill.id for skill in library.list_skills("alice")} == {s.id for s in skills}


@pytest.mark.parametrize("caller", CALLERS.values(), ids=CALLERS.keys())
def test_everyone_creates_and_updates_their_own_records(library: Library, caller: Caller) -> None:
    for record in (make_memory(), make_skill()):
        created = library.create(record, caller)
        updated = library.update(created, caller, expected_version=1)

        assert updated.version == 2


@pytest.mark.parametrize("caller", CALLERS.values(), ids=CALLERS.keys())
def test_another_users_record_does_not_exist(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    for record in (make_memory(owner="bob"), make_skill(owner="bob")):
        store.insert(record)
        store.save_version(record)
        calls: list[Callable[[], object]] = [
            lambda record=record: library.get(record.id, caller),
            lambda record=record: library.list_versions(record.id, caller),
            lambda record=record: library.update(record, caller, expected_version=1),
            lambda record=record: library.delete(record.id, caller),
            lambda record=record: library.restore(record.id, 1, caller, expected_version=1),
        ]
        for call in calls:
            with pytest.raises(RecordNotFoundError):
                call()
        with pytest.raises(NotAllowedError):
            library.create(record, caller)

        assert store.get(record.id) == record


@pytest.mark.parametrize("caller", [USER, AGENT, ADMIN_AGENT], ids=["user", "agent", "admin-agent"])
def test_only_an_administrator_in_person_manages_a_shared_record(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    shared = make_skill(owner=SHARED_SCOPE)
    store.insert(shared)

    with pytest.raises(NotAllowedError):
        library.create(make_skill("other", owner=SHARED_SCOPE), caller)
    with pytest.raises(NotAllowedError):
        library.update(shared, caller, expected_version=1)
    with pytest.raises(NotAllowedError):
        library.delete(shared.id, caller)
    with pytest.raises(NotAllowedError):
        library.restore(shared.id, 1, caller, expected_version=1)
    with pytest.raises(NotAllowedError):
        library.list_versions(shared.id, caller)

    assert store.get(shared.id) == shared


def test_an_administrator_manages_shared_skills(library: Library, store: LibraryStore) -> None:
    shared = library.create(make_skill(owner=SHARED_SCOPE), ADMIN)
    library.update(shared, ADMIN, expected_version=1)
    assert library.list_versions(shared.id, ADMIN) == [shared]
    restored = library.restore(shared.id, 1, ADMIN, expected_version=2)
    assert restored.owner == SHARED_SCOPE

    library.delete(shared.id, ADMIN)

    assert store.get(shared.id) is None


@pytest.mark.parametrize("caller", [AGENT, ADMIN_AGENT], ids=["agent", "admin-agent"])
def test_an_agent_neither_deletes_a_skill_nor_restores(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    memory, skill = make_memory(), make_skill()
    store.insert(memory)
    store.insert(skill)

    with pytest.raises(NotAllowedError):
        library.delete(skill.id, caller)
    for record in (memory, skill):
        with pytest.raises(NotAllowedError):
            library.restore(record.id, 1, caller, expected_version=1)

    assert store.get(skill.id) == skill


def test_a_hidden_memory_does_not_exist_for_an_agent(library: Library, store: LibraryStore) -> None:
    hidden = make_memory(deleted_at=datetime.now(UTC))
    store.insert(hidden)

    with pytest.raises(RecordNotFoundError):
        library.get(hidden.id, AGENT)
    with pytest.raises(RecordNotFoundError):
        library.list_versions(hidden.id, AGENT)
    with pytest.raises(RecordNotFoundError):
        library.update(hidden, AGENT, expected_version=1)
    with pytest.raises(RecordNotFoundError):
        library.delete(hidden.id, AGENT)
    assert library.get(hidden.id, USER) == hidden


@pytest.mark.parametrize(
    "scope", [make_scope("hr"), make_scope(customer="contoso"), make_scope("hr", customer="acme")]
)
def test_an_agent_acts_only_on_the_records_whose_conditions_it_meets(
    library: Library, store: LibraryStore, scope: Scope
) -> None:
    outside = make_memory(scope=scope)
    store.insert(outside)

    for call in (
        lambda: library.get(outside.id, AGENT),
        lambda: library.update(outside, AGENT, expected_version=1),
        lambda: library.delete(outside.id, AGENT),
    ):
        with pytest.raises(RecordNotFoundError):
            call()

    assert store.get(outside.id) == outside
    assert library.get(outside.id, USER) == outside


def test_an_agent_without_a_match_meets_no_condition(library: Library, store: LibraryStore) -> None:
    common, scoped = make_memory(), make_memory(scope=make_scope("support"))
    store.insert(common)
    store.insert(scoped)
    agent = make_caller(agent="@Helper")

    assert library.get(common.id, agent) == common
    with pytest.raises(RecordNotFoundError):
        library.get(scoped.id, agent)


def test_the_untagged_memories_can_be_left_out(library: Library, store: LibraryStore) -> None:
    style = make_memory("a", tag="style")
    for memory in (style, make_memory("b"), make_memory("c", tag="family")):
        store.insert(memory)

    found = library.select_memories("alice", ScopeMatch(), tags=["style"], limit=1, untagged=False)

    assert (found.memories, found.left_out, found.other_tags) == ([style], 0, ["family"])


def test_the_shared_scope_is_not_a_user(library: Library, store: LibraryStore) -> None:
    caller = make_caller(SHARED_SCOPE, admin=True)
    shared = make_skill(owner=SHARED_SCOPE)
    store.insert(shared)
    calls: list[Callable[[], object]] = [
        lambda: library.get(shared.id, caller),
        lambda: library.list_versions(shared.id, caller),
        lambda: library.create(make_skill("other", owner=SHARED_SCOPE), caller),
        lambda: library.update(shared, caller, expected_version=1),
        lambda: library.delete(shared.id, caller),
        lambda: library.restore(shared.id, 1, caller, expected_version=1),
        lambda: library.select_memories(SHARED_SCOPE, ScopeMatch(), tags=[], limit=1),
        lambda: library.select_skills(SHARED_SCOPE, ScopeMatch(), limit=1),
        lambda: library.list_memories(SHARED_SCOPE),
        lambda: library.list_skills(SHARED_SCOPE),
    ]
    for call in calls:
        with pytest.raises(NotAllowedError):
            call()


def test_the_checks_run_from_found_to_rules(library: Library, store: LibraryStore) -> None:
    shared = make_skill(owner=SHARED_SCOPE)
    store.insert(shared)
    broken = shared.model_copy(update={"name": ""})

    with pytest.raises(NotAllowedError):
        library.update(broken, USER, expected_version=9)
    with pytest.raises(RecordChangedError):
        library.update(broken, ADMIN, expected_version=9)
    with pytest.raises(RuleRefusedError):
        library.update(broken, ADMIN, expected_version=1)


def test_a_memory_does_not_update_a_skill(library: Library, store: LibraryStore) -> None:
    memory, skill = make_memory(), make_skill()
    store.insert(memory)
    store.insert(skill)

    with pytest.raises(RecordNotFoundError):
        library.update(make_memory(id=skill.id), USER, expected_version=1)
    with pytest.raises(RecordNotFoundError):
        library.update(make_skill(id=memory.id), USER, expected_version=1)


# --- Creating ---


@pytest.mark.parametrize("make", [make_memory, make_skill])
def test_create_sets_what_is_not_the_callers(
    library: Library, store: LibraryStore, make: Callable[..., MemoryRecord | SkillRecord]
) -> None:
    old = datetime(2000, 1, 1, tzinfo=UTC)
    extra = {"deleted_at": old} if make is make_memory else {"based_on": 9}
    sent = make(
        version=9,
        created_at=old,
        updated_at=old,
        author=Author(user_id="mallory"),
        proposal=Proposal(status="pending", at=old),
        **extra,
    )
    before = datetime.now(UTC)

    created = library.create(sent, AGENT)

    assert store.get(created.id) == created
    assert created.id != sent.id
    assert created.version == 1
    assert before <= created.created_at == created.updated_at <= datetime.now(UTC)
    assert created.author == AGENT.author
    assert created.proposal is None
    if isinstance(created, MemoryRecord):
        assert created.deleted_at is None
    else:
        assert created.based_on is None


def test_texts_are_trimmed_and_content_is_not(library: Library) -> None:
    memory = library.create(make_memory("  text \n", tag="  Family "), USER)
    untagged = library.create(make_memory("other", tag="  "), USER)
    skill = library.create(make_skill(" name ", description=" what ", content=" body \n"), USER)

    assert isinstance(memory, MemoryRecord) and isinstance(untagged, MemoryRecord)
    assert isinstance(skill, SkillRecord)
    assert (memory.text, memory.tag, untagged.tag) == ("text", "family", None)
    assert (skill.name, skill.description, skill.content) == ("name", "what", " body \n")


# --- Which shared skill a skill is based on ---


def test_based_on_is_the_version_of_the_shared_skill_it_replaces(
    library: Library, store: LibraryStore
) -> None:
    store.insert(make_skill(owner=SHARED_SCOPE, version=4))
    store.insert(make_skill(owner=SHARED_SCOPE, scope=make_scope("support"), version=6))

    skill = library.create(make_skill(based_on=1), USER)
    assert isinstance(skill, SkillRecord) and skill.based_on == 4

    elsewhere = skill.model_copy(update={"scope": make_scope("support"), "based_on": 1})
    moved = library.update(elsewhere, USER, expected_version=1)
    assert isinstance(moved, SkillRecord) and moved.based_on == 6

    renamed = library.update(moved.model_copy(update={"name": "billing"}), USER, expected_version=2)
    assert isinstance(renamed, SkillRecord) and renamed.based_on is None


def test_an_update_of_the_text_keeps_based_on(library: Library, store: LibraryStore) -> None:
    shared = make_skill(owner=SHARED_SCOPE, version=4)
    store.insert(shared)
    skill = library.create(make_skill(), USER)
    store.update(shared.model_copy(update={"version": 5}), expected_version=4)

    edited = skill.model_copy(update={"content": "new", "based_on": 5})
    updated = library.update(edited, USER, expected_version=1)

    assert isinstance(updated, SkillRecord)
    assert (updated.content, updated.based_on) == ("new", 4)


# --- Limits ---


def _metadata(*pairs: tuple[str, str]) -> Scope:
    return Scope(metadata=[MetadataValue(key=key, value=value) for key, value in pairs])


@pytest.mark.parametrize(
    "fields",
    [
        {"text": " "},
        {"text": "x" * 301},
        {"tag": "x" * 101},
        {"tag": "a\nb"},
        {"scope": make_scope("a/b")},
        {"scope": make_scope("support\n")},
        {"scope": make_scope("x" * 129)},
        {"scope": _metadata(("customer-acme__case", "42"))},
        {"scope": _metadata(("case", "1"), ("case", "2"))},
        {"scope": _metadata(("case", ""))},
        {"scope": _metadata(("case", "x" * 1020))},
        {"scope": _metadata(("case", "é" * 170))},
        {"text": "a\x00b"},
        {"tag": "a\ud800b"},
        {"scope": _metadata(("case", "a\x00b"))},
        {"scope": _metadata(("case", "a\udfffb"))},
    ],
    ids=lambda fields: str(fields)[:60],
)
def test_a_memory_over_a_limit_is_refused(
    library: Library, store: LibraryStore, fields: dict[str, object]
) -> None:
    _assert_refused(library, store, make_memory(), make_memory(**fields))


@pytest.mark.parametrize(
    "fields",
    [
        {"name": " "},
        {"name": "x" * 101},
        {"name": "a\u2028b"},
        {"description": ""},
        {"description": "x" * 301},
        {"description": "a\rb"},
        {"content": " \n"},
        {"content": "x" * 20_001},
        {"name": "a\x00b"},
        {"description": "a\ud800b"},
        {"content": "a\x00b"},
        {"content": "a\udfffb"},
        {"scope": _metadata(("case", "a\ud800b"))},
    ],
    ids=lambda fields: str(fields)[:30],
)
def test_a_skill_over_a_limit_is_refused(
    library: Library, store: LibraryStore, fields: dict[str, object]
) -> None:
    _assert_refused(library, store, make_skill(), make_skill(**fields))


def _assert_refused(
    library: Library,
    store: LibraryStore,
    stored: MemoryRecord | SkillRecord,
    refused: MemoryRecord | SkillRecord,
) -> None:
    """*refused* can be neither created, nor written over *stored*. Nothing is written."""
    store.insert(stored)
    with pytest.raises(RuleRefusedError):
        library.create(refused, USER)
    with pytest.raises(RuleRefusedError):
        library.update(refused.model_copy(update={"id": stored.id}), USER, expected_version=1)
    assert len([*store.find_memories(owners=["alice"]), *store.find_skills(owners=["alice"])]) == 1
    assert store.get(stored.id) == stored
    assert store.list_versions(stored.id) == []


def test_a_version_that_cannot_be_stored_is_not_restored(
    library: Library, store: LibraryStore
) -> None:
    current = make_skill(version=2)
    old = current.model_copy(update={"version": 1, "content": "a\x00b"})
    store.insert(current)
    store.save_version(old)

    with pytest.raises(RuleRefusedError):
        library.restore(current.id, 1, USER, expected_version=2)

    assert store.get(current.id) == current
    assert store.list_versions(current.id) == [old]


@pytest.mark.parametrize("user_id", ["", "é" * 128], ids=["empty", "256-bytes"])
def test_an_owner_has_1_to_255_bytes(library: Library, user_id: str) -> None:
    with pytest.raises(RuleRefusedError):
        library.create(make_memory(owner=user_id), make_caller(user_id))


def test_every_limit_is_included(library: Library) -> None:
    owner = "x" * 255
    # "case-" and the value make 1,024 bytes.
    scope = Scope(
        scope_id="aZ0._-" + "x" * 122, metadata=[MetadataValue(key="case", value="x" * 1019)]
    )
    memory = make_memory("x" * 300, tag="x" * 100, scope=scope, owner=owner)
    skill = make_skill(
        "é" * 100, description="x" * 300, content="x" * 20_000, scope=scope, owner=owner
    )

    assert library.create(memory, make_caller(owner)).version == 1
    assert library.create(skill, make_caller(owner)).version == 1


def test_a_shared_record_has_no_metadata_condition(library: Library, store: LibraryStore) -> None:
    refused = make_skill(owner=SHARED_SCOPE, scope=make_scope(customer="acme"))
    with pytest.raises(RuleRefusedError):
        library.create(refused, ADMIN)
    shared = make_skill(owner=SHARED_SCOPE)
    store.insert(shared)

    with pytest.raises(RuleRefusedError):
        library.update(refused.model_copy(update={"id": shared.id}), ADMIN, expected_version=1)

    assert store.get(shared.id) == shared


def test_a_shared_memory_is_refused(library: Library, store: LibraryStore) -> None:
    with pytest.raises(RuleRefusedError):
        library.create(make_memory(owner=SHARED_SCOPE), ADMIN)

    assert store.find_memories(owners=[SHARED_SCOPE]) == []


def test_a_taken_skill_name_is_refused(library: Library) -> None:
    library.create(make_skill(), USER)
    other = library.create(make_skill("billing"), USER)

    with pytest.raises(NameTakenError):
        library.create(make_skill(" refund "), USER)
    with pytest.raises(NameTakenError):
        library.update(other.model_copy(update={"name": "refund"}), USER, expected_version=1)

    assert library.get(other.id, USER) == other
    assert library.list_versions(other.id, USER) == []


# --- Duplicates ---


@pytest.mark.parametrize("owner", ["alice", SHARED_SCOPE])
def test_a_duplicate_memory_is_refused_with_the_id_of_the_other(
    library: Library, store: LibraryStore, owner: str
) -> None:
    scope = make_scope("support", customer="acme")
    first = make_memory(owner=owner, scope=scope)
    second = make_memory("Something else", scope=scope)
    store.insert(first)
    store.insert(second)

    with pytest.raises(RuleRefusedError, match=str(first.id)):
        library.create(make_memory(f" {first.text} ", scope=scope, tag="other"), USER)
    with pytest.raises(RuleRefusedError, match=str(first.id)):
        library.update(second.model_copy(update={"text": first.text}), USER, expected_version=1)


def test_the_same_text_is_accepted_elsewhere(library: Library, store: LibraryStore) -> None:
    store.insert(make_memory(owner="bob"))
    store.insert(make_memory(deleted_at=datetime.now(UTC)))
    store.insert(make_memory(scope=make_scope("support")))
    store.insert(make_memory(scope=make_scope(customer="acme")))

    created = library.create(make_memory(), USER)

    assert library.update(created, USER, expected_version=1).version == 2


def test_a_hidden_memory_may_be_edited_into_a_duplicate(
    library: Library, store: LibraryStore
) -> None:
    visible, hidden = make_memory(), make_memory("other", deleted_at=datetime.now(UTC))
    store.insert(visible)
    store.insert(hidden)

    edited = library.update(
        hidden.model_copy(update={"text": visible.text, "deleted_at": None}),
        USER,
        expected_version=1,
    )

    assert isinstance(edited, MemoryRecord) and edited.deleted_at == hidden.deleted_at
    with pytest.raises(RuleRefusedError, match=str(visible.id)):
        library.restore(hidden.id, 2, USER, expected_version=2)


# --- Updating ---


def test_update_changes_the_editable_fields_and_the_scope_only(
    library: Library, store: LibraryStore
) -> None:
    memory = library.create(make_memory(tag="old"), USER)
    sent = make_memory(
        "new",
        id=memory.id,
        tag="new",
        scope=make_scope("support"),
        owner="bob",
        author=Author(user_id="mallory"),
        version=50,
        created_at=datetime(2000, 1, 1, tzinfo=UTC),
        updated_at=datetime(2000, 1, 1, tzinfo=UTC),
        proposal=Proposal(status="pending", at=datetime.now(UTC)),
        deleted_at=datetime.now(UTC),
    )

    updated = library.update(sent, AGENT, expected_version=1)

    assert updated.updated_at > memory.updated_at
    assert updated == memory.model_copy(
        update={
            "text": "new",
            "tag": "new",
            "scope": make_scope("support"),
            "author": AGENT.author,
            "version": 2,
            "updated_at": updated.updated_at,
        }
    )
    assert store.get(memory.id) == updated
    assert library.list_versions(memory.id, USER) == [memory]


def test_a_changed_record_is_refused_by_the_library(library: Library, store: LibraryStore) -> None:
    memory = library.create(make_memory(), USER)
    changed = library.update(memory, USER, expected_version=1)

    with pytest.raises(RecordChangedError):
        library.update(memory, USER, expected_version=1)
    with pytest.raises(RecordChangedError):
        library.restore(memory.id, 1, USER, expected_version=1)

    assert store.get(memory.id) == changed


@pytest.mark.parametrize("operation", ["update", "hide", "restore"])
def test_a_change_noticed_by_the_store_is_refused(store: LibraryStore, operation: str) -> None:
    brittle = BrittleStore(store)
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    other = memory.model_copy(update={"text": "from another process", "version": 2})
    brittle.before["update"] = lambda: _update(store, other)

    with pytest.raises(RecordChangedError):
        _change(library, memory, operation)

    assert store.get(memory.id) == other


def _update(store: LibraryStore, record: MemoryRecord | SkillRecord) -> None:
    assert store.update(record, expected_version=record.version - 1)


def _change(library: Library, record: MemoryRecord | SkillRecord, operation: str) -> None:
    """Write a new version of *record*, by each of the three operations that do."""
    if operation == "update":
        library.update(record, USER, expected_version=record.version)
    elif operation == "hide":
        library.delete(record.id, AGENT)
    else:
        library.restore(record.id, record.version, USER, expected_version=record.version)


@pytest.mark.parametrize("operation", ["update", "hide", "restore"])
def test_an_unknown_field_survives(library: Library, store: LibraryStore, operation: str) -> None:
    stored = MemoryWithExtraField(
        owner="alice", author=Author(user_id="alice"), text="text", extra_field="sentinel"
    )
    store.insert(stored)
    plain = make_memory("text", id=stored.id)

    _change(library, plain, operation)

    result = store.get(stored.id)
    assert isinstance(result, MemoryWithExtraField)
    assert (result.version, result.extra_field) == (2, "sentinel")


def test_twenty_earlier_versions_are_kept(library: Library, store: LibraryStore) -> None:
    record = library.create(make_memory(), USER)
    for _ in range(25):
        record = library.update(record, USER, expected_version=record.version)

    assert record.version == 26
    assert _versions(store, record.id) == list(range(25, 5, -1))
    assert library.list_versions(record.id, USER) == store.list_versions(record.id)


# --- Deleting and restoring ---


@pytest.mark.parametrize("caller", [AGENT, ADMIN_AGENT], ids=["agent", "admin-agent"])
def test_an_agent_hides_a_memory_as_a_new_version(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    memory = library.create(make_memory(), USER)

    library.delete(memory.id, caller)

    hidden = library.get(memory.id, USER)
    assert isinstance(hidden, MemoryRecord) and isinstance(memory, MemoryRecord)
    assert hidden.deleted_at is not None
    assert (hidden.version, hidden.text, hidden.author) == (2, memory.text, AGENT.author)
    assert store.list_versions(memory.id) == [memory]
    selection = library.select_memories("alice", ScopeMatch(), tags=[], limit=10)
    assert (selection.memories, selection.left_out) == ([], 0)


@pytest.mark.parametrize("caller", [USER, ADMIN], ids=["user", "admin"])
@pytest.mark.parametrize("record", [make_memory(), make_skill()], ids=["memory", "skill"])
def test_a_person_deletes_for_good(
    library: Library, store: LibraryStore, record: MemoryRecord | SkillRecord, caller: Caller
) -> None:
    created = library.create(record, USER)
    library.update(created, USER, expected_version=1)

    library.delete(created.id, caller)

    assert store.get(created.id) is None
    assert store.list_versions(created.id) == []


@pytest.mark.parametrize("caller", [USER, ADMIN], ids=["user", "admin"])
def test_restore_writes_an_earlier_version_again(
    library: Library, store: LibraryStore, caller: Caller
) -> None:
    first = library.create(make_memory("first", tag="old", scope=make_scope("support")), AGENT)
    second = library.update(make_memory("second", id=first.id), AGENT, expected_version=1)
    library.delete(first.id, AGENT)

    restored = library.restore(first.id, 1, caller, expected_version=3)

    assert restored == first.model_copy(
        update={"version": 4, "author": caller.author, "updated_at": restored.updated_at}
    )
    assert restored.updated_at > second.updated_at
    assert store.get(first.id) == restored
    assert _versions(store, first.id) == [3, 2, 1]


def test_the_current_version_of_a_hidden_memory_is_restored(library: Library) -> None:
    memory = library.create(make_memory(), USER)
    library.delete(memory.id, AGENT)

    restored = library.restore(memory.id, 2, USER, expected_version=2)

    assert isinstance(restored, MemoryRecord)
    assert (restored.version, restored.deleted_at) == (3, None)


def test_an_unknown_version_is_not_found(library: Library, store: LibraryStore) -> None:
    memory = library.create(make_memory(), USER)

    with pytest.raises(RecordNotFoundError):
        library.restore(memory.id, 2, USER, expected_version=1)

    assert store.get(memory.id) == memory


def test_a_restored_skill_name_can_be_taken(library: Library) -> None:
    skill = library.create(make_skill(), USER)
    library.update(skill.model_copy(update={"name": "billing"}), USER, expected_version=1)
    library.create(make_skill(), USER)

    with pytest.raises(NameTakenError):
        library.restore(skill.id, 1, USER, expected_version=2)


# --- The order of the writes ---


@pytest.fixture
def brittle(store: LibraryStore) -> BrittleStore:
    return BrittleStore(store)


@pytest.mark.parametrize("operation", ["update", "hide", "restore"])
def test_a_write_stopped_before_the_update_changes_nothing(
    brittle: BrittleStore, store: LibraryStore, operation: str
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    brittle.fail("update")

    with pytest.raises(StoreDownError):
        _change(library, memory, operation)

    assert store.get(memory.id) == memory
    assert _versions(store, memory.id) == [1]
    assert library.list_versions(memory.id, USER) == []

    _change(library, memory, operation)
    assert library.list_versions(memory.id, USER) == [memory]


@pytest.mark.parametrize("operation", ["update", "hide", "restore"])
def test_a_write_stopped_before_the_cleaning_leaves_one_version_too_many(
    brittle: BrittleStore, store: LibraryStore, operation: str
) -> None:
    library = Library(brittle)
    record = library.create(make_memory(), USER)
    for _ in range(20):
        record = library.update(record, USER, expected_version=record.version)
    brittle.fail("remove_versions")

    with pytest.raises(StoreDownError):
        _change(library, record, operation)

    current = library.get(record.id, USER)
    assert current.version == 22
    assert _versions(store, record.id) == list(range(21, 0, -1))

    library.update(current, USER, expected_version=22)
    assert _versions(store, record.id) == list(range(22, 2, -1))


@pytest.mark.parametrize("operation", ["update", "hide", "restore"])
def test_an_update_never_undoes_a_final_deletion(
    brittle: BrittleStore, store: LibraryStore, operation: str
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    brittle.before["save_version"] = lambda: Library(store).delete(memory.id, USER)

    with pytest.raises(RecordNotFoundError):
        _change(library, memory, operation)

    assert store.get(memory.id) is None
    assert store.list_versions(memory.id) == []


def test_a_deletion_stays_final_when_the_refused_update_stops(
    brittle: BrittleStore, store: LibraryStore
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)

    def delete_then_fail() -> None:
        Library(store).delete(memory.id, USER)
        brittle.fail("remove_versions")

    brittle.before["save_version"] = delete_then_fail
    with pytest.raises(StoreDownError):
        library.update(memory, USER, expected_version=1)

    for call in (library.get, library.list_versions):
        with pytest.raises(RecordNotFoundError):
            call(memory.id, USER)
    with pytest.raises(RecordNotFoundError):
        library.update(memory, USER, expected_version=1)


def test_a_final_deletion_that_stopped_can_run_again(
    brittle: BrittleStore, store: LibraryStore
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    current = library.update(memory, USER, expected_version=1)
    brittle.fail("remove")

    with pytest.raises(StoreDownError):
        library.delete(memory.id, USER)
    assert store.get(memory.id) == current
    assert store.list_versions(memory.id) == []

    brittle.calls.clear()
    library.delete(memory.id, USER)
    assert store.get(memory.id) is None
    assert brittle.calls == ["get", "remove_versions", "remove", "remove_versions"]


def test_a_final_deletion_removes_the_version_saved_meanwhile(
    brittle: BrittleStore, store: LibraryStore
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    brittle.before["remove"] = lambda: store.save_version(memory)

    library.delete(memory.id, USER)

    assert store.list_versions(memory.id) == []


def test_a_final_deletion_that_stopped_at_the_end_is_done(
    brittle: BrittleStore, store: LibraryStore
) -> None:
    library = Library(brittle)
    memory = library.create(make_memory(), USER)
    brittle.before["remove"] = lambda: brittle.fail("remove_versions")

    with pytest.raises(StoreDownError):
        library.delete(memory.id, USER)

    assert store.get(memory.id) is None
    with pytest.raises(RecordNotFoundError):
        library.delete(memory.id, USER)


# --- Choosing ---

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SCOPES = {
    "common": make_scope(),
    "scope-id": make_scope("support"),
    "metadata": make_scope(customer="acme"),
    "case": make_scope(customer="acme", case="42"),
    "both": make_scope("sales", customer="acme"),
}
BEST_FIRST = ["both", "case", "metadata", "scope-id", "common"]


def test_the_most_precise_records_come_first(library: Library, store: LibraryStore) -> None:
    """The least precise is the newest, so the date alone gives the reverse order."""
    for age, name in enumerate(BEST_FIRST):
        fields = {"scope": SCOPES[name], "updated_at": NOW + timedelta(days=age)}
        store.insert(make_memory(name, **fields))
        store.insert(make_skill(name, **fields))

    memories = library.select_memories("alice", SUPPORT_AT_ACME, tags=[], limit=3)
    skills = library.select_skills("alice", SUPPORT_AT_ACME, limit=3)

    assert [memory.text for memory in memories.memories] == BEST_FIRST[:3]
    assert [skill.name for skill in skills.skills] == BEST_FIRST[:3]
    assert memories.left_out == skills.left_out == 2


def test_at_one_level_the_newest_comes_first(library: Library, store: LibraryStore) -> None:
    for name, day in (("old", 1), ("new", 3), ("middle", 2)):
        store.insert(make_memory(name, updated_at=NOW + timedelta(days=day)))
        store.insert(make_skill(name, updated_at=NOW + timedelta(days=day), owner=SHARED_SCOPE))

    memories = library.select_memories("alice", ScopeMatch(), tags=[], limit=5)
    skills = library.select_skills("alice", ScopeMatch(), limit=5)

    assert [memory.text for memory in memories.memories] == ["new", "middle", "old"]
    assert [skill.name for skill in skills.skills] == ["new", "middle", "old"]
    assert memories.left_out == skills.left_out == 0


def test_the_conditions_and_the_owner_filter_the_selection(
    library: Library, store: LibraryStore
) -> None:
    for fields in ({"owner": "bob"}, {"scope": make_scope("other")}):
        store.insert(make_memory(**fields))
        store.insert(make_skill(**fields))

    memories = library.select_memories("alice", SUPPORT_AT_ACME, tags=[], limit=5)
    skills = library.select_skills("alice", SUPPORT_AT_ACME, limit=5)

    assert (memories.memories, memories.left_out) == ([], 0)
    assert (skills.skills, skills.left_out) == ([], 0)


def test_tags_filter_and_the_others_are_listed(library: Library, store: LibraryStore) -> None:
    for tag in ("family", "work", "greetings", None):
        store.insert(make_memory(str(tag), tag=tag))
    store.insert(make_memory("hidden", tag="secret", deleted_at=NOW))
    store.insert(make_memory("elsewhere", tag="other", scope=make_scope("other")))

    some = library.select_memories("alice", ScopeMatch(), tags=[" Family "], limit=1)
    every = library.select_memories("alice", ScopeMatch(), tags=[], limit=5)

    assert some.memories[0].text in ("family", "None")
    assert some.left_out == 1
    assert some.other_tags == ["greetings", "work"]
    assert len(every.memories) == 4
    assert every.other_tags == []


@pytest.mark.parametrize(
    ("winner", "loser"),
    [
        pytest.param(
            {"owner": SHARED_SCOPE, "scope": SCOPES["scope-id"]}, {}, id="precise-before-personal"
        ),
        pytest.param({"scope": SCOPES["case"]}, {"scope": SCOPES["metadata"]}, id="more-keys"),
        pytest.param({}, {"owner": SHARED_SCOPE}, id="personal-before-shared"),
        pytest.param(
            {"scope": make_scope("sales")},
            {"scope": make_scope("support"), "owner": SHARED_SCOPE},
            id="personal-before-first-scope-id",
        ),
        pytest.param(
            {"scope": make_scope("support")}, {"scope": make_scope("sales")}, id="first-scope-id"
        ),
    ],
)
def test_one_of_two_skills_with_the_same_name_is_seen(
    library: Library, store: LibraryStore, winner: dict[str, object], loser: dict[str, object]
) -> None:
    best = make_skill(**winner, updated_at=NOW)
    store.insert(best)
    store.insert(make_skill(**loser, updated_at=NOW + timedelta(days=1)))

    selection = library.select_skills("alice", SUPPORT_AT_ACME, limit=5)

    assert [skill.id for skill in selection.skills] == [best.id]
    assert selection.left_out == 0
