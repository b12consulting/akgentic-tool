"""What every ``LibraryStore`` does. Nothing here knows which backend runs."""

from __future__ import annotations

import random
import string
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier

import pytest

from akgentic.tool.library import (
    SHARED_SCOPE,
    Author,
    LibraryStore,
    MemoryRecord,
    NameTakenError,
    Proposal,
    Scope,
    ScopeMatch,
    SkillRecord,
    SkillSummary,
)
from akgentic.tool.library.library import MAX_METADATA_KEY_BYTES, MAX_NAME, MAX_OWNER_BYTES
from tests.library.conftest import make_memory, make_scope, make_skill

TEXTS = [
    "Préfère le café à 10 h — merci 🙂",
    "one\r\ntwo\rthree\n",
    "  spaces around  ",
    "\n\n  indented\n\ttab\n\n",
    "key: value\n- item\n# comment",
    "---\n...\n",
    "null",
    "2026-01-01",
    "'quoted' \"twice\" \\n",
    "\x85next\u2028line\ufeff",
    "word " * 100,
]


class MemoryWithExtraField(MemoryRecord):
    """A record written by a later version of the model."""

    extra_field: str = "default"


class SkillWithExtraField(SkillRecord):
    """The same, for a skill."""

    extra_field: str = "default"


# --- Reading back ---


@pytest.mark.parametrize("text", TEXTS)
def test_a_record_reads_back_equal_whatever_its_text(store: LibraryStore, text: str) -> None:
    memory = make_memory(text, tag=text)
    skill = make_skill(content=text, description=text)

    store.insert(memory)
    store.insert(skill)

    assert store.get(memory.id) == memory
    assert store.get(skill.id) == skill


def test_every_field_reads_back(store: LibraryStore) -> None:
    now = datetime.now(UTC)
    author = Author(user_id="alice", team_id=uuid.uuid4(), agent="@Helper")
    common = {
        "scope": make_scope("support", customer="ACME & co", case="42"),
        "author": author,
        "proposal": Proposal(status="refused", at=now, reason="Too long"),
        "version": 7,
    }
    memory = make_memory(tag="family", deleted_at=now, **common)
    skill = make_skill(based_on=3, **common)

    store.insert(memory)
    store.insert(skill)

    assert store.get(memory.id) == memory
    assert store.get(skill.id) == skill


def test_a_field_added_later_is_kept(store: LibraryStore) -> None:
    memory = MemoryWithExtraField(**dict(make_memory()), extra_field="sentinel")
    skill = SkillWithExtraField(**dict(make_skill()), extra_field="sentinel")

    for record in (memory, skill):
        store.insert(record)
        store.save_version(record)

        # Equality includes the class.
        assert store.get(record.id) == record
        assert store.list_versions(record.id) == [record]


def test_the_longest_skill_is_stored(store: LibraryStore) -> None:
    """Random characters: Postgres compresses the others before it measures the index entry."""
    letters = string.ascii_letters + string.digits
    chosen = random.Random(74)
    case = "".join(chosen.choices(letters, k=MAX_METADATA_KEY_BYTES - len("case-")))
    skill = make_skill(
        "".join(chr(chosen.randrange(0x20000, 0x2A000)) for _ in range(MAX_NAME)),
        owner="".join(chosen.choices(letters, k=MAX_OWNER_BYTES)),
        scope=make_scope("".join(chosen.choices(letters, k=128)), case=case),
    )

    store.insert(skill)

    assert store.get(skill.id) == skill


def test_an_unknown_record_is_none(store: LibraryStore) -> None:
    assert store.get(uuid.uuid4()) is None


# --- Searching ---


def test_an_empty_store_finds_nothing(store: LibraryStore) -> None:
    assert store.find_memories(owners=["alice"]) == []
    assert store.find_skills(owners=["alice"]) == []


def test_only_the_records_of_the_owners_are_found(store: LibraryStore) -> None:
    for owner in ("alice", "bob", SHARED_SCOPE):
        store.insert(make_memory(owner=owner))
        store.insert(make_skill(owner=owner))

    memories = store.find_memories(owners=["alice", SHARED_SCOPE])
    skills = store.find_skills(owners=["alice", SHARED_SCOPE], match=ScopeMatch())

    assert {memory.owner for memory in memories} == {"alice", SHARED_SCOPE}
    assert {skill.owner for skill in skills} == {"alice", SHARED_SCOPE}
    assert store.find_memories(owners=[]) == []


@pytest.mark.parametrize(
    ("scope", "seen"),
    [
        pytest.param(make_scope(), True, id="no-condition"),
        pytest.param(make_scope("support"), True, id="scope-id"),
        pytest.param(make_scope(customer="acme"), True, id="metadata"),
        pytest.param(make_scope("support", customer="acme"), True, id="both"),
        pytest.param(make_scope("support", customer="contoso"), False, id="other-metadata"),
        pytest.param(make_scope("sales", customer="acme"), False, id="other-scope-id"),
    ],
)
def test_a_record_matches_when_all_its_conditions_hold(
    store: LibraryStore, scope: Scope, seen: bool
) -> None:
    match = ScopeMatch(
        scope_ids=["support"], metadata_keys=[make_scope(customer="acme").metadata_key]
    )
    store.insert(make_memory(scope=scope))
    store.insert(make_skill(scope=scope))

    assert len(store.find_memories(owners=["alice"], match=match)) == seen
    assert len(store.find_skills(owners=["alice"], match=match)) == seen
    assert len(store.find_memories(owners=["alice"])) == 1
    assert len(store.find_skills(owners=["alice"])) == 1


def test_a_hidden_memory_is_found(store: LibraryStore) -> None:
    hidden = make_memory(deleted_at=datetime.now(UTC))
    store.insert(hidden)

    assert store.find_memories(owners=["alice"], match=ScopeMatch()) == [hidden]


def test_a_skill_is_found_without_its_content(store: LibraryStore) -> None:
    skill = make_skill(scope=make_scope("support", customer="acme"), based_on=2)
    store.insert(skill)

    (found,) = store.find_skills(owners=["alice"])

    assert type(found) is SkillSummary
    fields = SkillSummary.model_fields
    assert all(getattr(found, name) == getattr(skill, name) for name in fields)


# --- Updating ---


def test_update_writes_on_the_expected_version_only(store: LibraryStore) -> None:
    memory = make_memory()
    store.insert(memory)
    second = memory.model_copy(update={"version": 2, "text": "second"})
    stale = memory.model_copy(update={"version": 2, "text": "stale"})

    assert store.update(second, expected_version=1) is True
    assert store.update(stale, expected_version=1) is False
    assert store.get(memory.id) == second


def test_update_of_a_missing_record_writes_nothing(store: LibraryStore) -> None:
    memory = make_memory()

    assert store.update(memory, expected_version=1) is False
    assert store.get(memory.id) is None


def test_one_of_two_concurrent_updates_wins(store: LibraryStore) -> None:
    current = make_skill()
    store.insert(current)

    with ThreadPoolExecutor(2) as pool:
        for version in range(1, 21):
            start = Barrier(2)

            def write(
                content: str, version: int = version, start: Barrier = start
            ) -> SkillRecord | None:
                new = current.model_copy(update={"version": version + 1, "content": content})
                start.wait(timeout=10)
                return new if store.update(new, expected_version=version) else None

            winners = [new for new in pool.map(write, ["left", "right"]) if new is not None]

            assert len(winners) == 1
            assert store.get(current.id) == winners[0]


# --- Unique name ---


def test_a_taken_name_is_refused(store: LibraryStore) -> None:
    scope = make_scope("support", customer="acme")
    store.insert(make_skill(scope=scope))
    other = make_skill("billing", scope=scope)
    store.insert(other)
    twin = make_skill(scope=scope)

    with pytest.raises(NameTakenError):
        store.insert(twin)
    with pytest.raises(NameTakenError):
        store.update(other.model_copy(update={"name": "refund", "version": 2}), expected_version=1)

    assert store.get(twin.id) is None
    assert store.get(other.id) == other


def test_one_of_two_concurrent_inserts_takes_the_name(store: LibraryStore) -> None:
    with ThreadPoolExecutor(2) as pool:
        for number in range(20):
            start = Barrier(2)

            def insert(skill: SkillRecord, start: Barrier = start) -> bool:
                start.wait(timeout=10)
                try:
                    store.insert(skill)
                except NameTakenError:
                    return False
                return True

            twins = [make_skill(f"skill {number}") for _ in range(2)]

            assert sorted(pool.map(insert, twins)) == [False, True]


def test_two_common_skills_with_one_name_are_refused(store: LibraryStore) -> None:
    """No condition is a value like another, not a ``NULL`` that differs from itself."""
    store.insert(make_skill())

    with pytest.raises(NameTakenError):
        store.insert(make_skill())


@pytest.mark.parametrize(
    "other",
    [
        make_skill(owner="bob", scope=make_scope("support", customer="acme")),
        make_skill(scope=make_scope("sales", customer="acme")),
        make_skill(scope=make_scope("support", customer="contoso")),
        make_skill(),
    ],
    ids=["owner", "scope-id", "metadata", "no-condition"],
)
def test_a_name_is_free_elsewhere(store: LibraryStore, other: SkillRecord) -> None:
    store.insert(make_skill(scope=make_scope("support", customer="acme")))

    store.insert(other)

    assert store.get(other.id) == other


def test_a_skill_keeps_its_own_name(store: LibraryStore) -> None:
    skill = make_skill()
    store.insert(skill)

    new = skill.model_copy(update={"version": 2, "content": "new"})
    assert store.update(new, expected_version=1) is True


# --- Removing, and earlier versions ---


@pytest.mark.parametrize("record", [make_memory(), make_skill()], ids=["memory", "skill"])
def test_versions_are_kept_apart_from_the_record(
    store: LibraryStore, record: MemoryRecord | SkillRecord
) -> None:
    store.insert(record)
    versions = [record.model_copy(update={"version": number}) for number in range(1, 13)]
    for version in versions:
        store.save_version(version)

    store.remove(record.id)

    assert store.get(record.id) is None
    assert store.list_versions(record.id) == versions[::-1]

    store.remove_versions(record.id, keep=3)
    assert [version.version for version in store.list_versions(record.id)] == [12, 11, 10]

    store.remove_versions(record.id)
    assert store.list_versions(record.id) == []


def test_saving_a_version_again_replaces_it(store: LibraryStore) -> None:
    memory = make_memory()
    store.save_version(memory)
    replacement = memory.model_copy(update={"text": "replaced"})

    store.save_version(replacement)

    assert store.list_versions(memory.id) == [replacement]


def test_concurrent_saves_of_one_version_all_succeed(store: LibraryStore) -> None:
    memory = make_memory()
    with ThreadPoolExecutor(4) as pool:
        for version in range(1, 21):
            start = Barrier(4)
            copy = memory.model_copy(update={"version": version})

            def save(_: int, copy: MemoryRecord = copy, start: Barrier = start) -> None:
                start.wait(timeout=10)
                store.save_version(copy)

            list(pool.map(save, range(4)))

            assert len(store.list_versions(memory.id)) == version


def test_removing_what_is_absent_does_nothing(store: LibraryStore) -> None:
    kept = make_memory()
    store.insert(kept)
    store.save_version(kept)

    store.remove(uuid.uuid4())
    store.remove_versions(uuid.uuid4())
    store.remove_versions(kept.id, keep=5)

    assert store.get(kept.id) == kept
    assert store.list_versions(kept.id) == [kept]
