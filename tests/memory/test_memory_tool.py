"""``MemoryTool`` on a YAML store, as an agent and a person use it."""

from __future__ import annotations

import gc
import logging
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from akgentic.core.orchestrator import Orchestrator
from akgentic.core.utils import SerializableBaseModel
from pydantic import ValidationError
from pydantic_ai import ModelRetry, Tool
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart

from akgentic.tool.core import ToolFactory, ToolState
from akgentic.tool.library import (
    LibraryStore,
    MemoryRecord,
    register_library_store,
    unregister_library_store,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from akgentic.tool.memory import Forget, Memories, MemoryTool, Remember
from akgentic.tool.memory.tool import STORE_FAILED
from tests.library.conftest import make_memory, make_scope, make_skill

SCOPED = {"scope_ids": ["support", "sales"], "scope_metadata_keys": ["customer", "case"]}
MARKER = "s3cret-marker"


class TeamMetadata(SerializableBaseModel):
    customer: str | None = "acme"
    case: int | None = 42


class Agent:
    """What the card needs of its agent. The orchestrator does not refer back to it."""

    def __init__(self, metadata: SerializableBaseModel | None, user_id: str | None) -> None:
        self.myAddress = SimpleNamespace(name="@Helper")  # noqa: N815 — protocol member name
        self.orchestrator = SimpleNamespace(name="@Orchestrator")
        self.team_id = uuid.uuid4()
        self.user_id = user_id
        self.state = SimpleNamespace(tool_state=ToolState())
        proxy = Mock(spec=Orchestrator)
        proxy.get_metadata.return_value = metadata
        self.proxy_ask = Mock(return_value=proxy)
        self.proxy_tell = Mock()

    def notify_event(self, event: object) -> None: ...


class Bound:
    """A card bound to an agent, with its tools as the agent gets them."""

    def __init__(
        self,
        metadata: SerializableBaseModel | None = None,
        user_id: str | None = "alice",
        **fields: Any,
    ) -> None:
        self.agent = Agent(metadata or TeamMetadata(), user_id)
        self.factory = ToolFactory([MemoryTool(**fields)], self.agent, ModelRetry)  # type: ignore[arg-type]
        self.tools: dict[str, Callable[..., str]] = {
            tool.__name__: tool for tool in self.factory.get_tools()
        }
        self.updater = self.factory.get_context_updater()
        self.history: list[ModelMessage] = []

    def turn(self) -> str | None:
        """Return what the agent's next turn adds to the conversation."""
        update = self.updater.compose_update(self.history)
        if update is not None:
            self.history.append(ModelRequest(parts=[UserPromptPart(content=update)]))
        return update

    def command(self) -> str:
        return str(self.factory.get_command_registry().dispatch("/memories"))

    def schema(self, tool: str) -> Mapping[str, Any]:
        return Tool(self.tools[tool]).tool_def.parameters_json_schema


class DownStore:
    """A store whose driver fails with a message that must not be repeated."""

    def __getattr__(self, name: str) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            raise ConnectionError(f"postgres://user:{MARKER}@host")

        return call


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "library"


@pytest.fixture(autouse=True)
def store(root: Path) -> Iterator[LibraryStore]:
    store = YamlLibraryStore(root)
    register_library_store(store)
    yield store
    unregister_library_store()


def _all(store: LibraryStore) -> list[MemoryRecord]:
    return store.find_memories(owners=["alice", "bob", "anonymous"])


def _only(store: LibraryStore) -> MemoryRecord:
    (memory,) = _all(store)
    return memory


def _damage(root: Path) -> Path:
    path = root / "memories" / f"{uuid.uuid4()}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"text: [{MARKER}", encoding="utf-8")
    return path


# --- The card and its binding ---


@pytest.mark.parametrize(
    "fields",
    [
        {"scope_ids": ["support", "support"]},
        {"scope_metadata_keys": ["customer", "customer"]},
        {"scope_ids": ["customer"], "scope_metadata_keys": ["customer"]},
        {"scope_ids": ["a/b"]},
        {"scope_ids": ["support\n"]},
        {"scope_ids": [""]},
        {"max_memories": 0},
        {"tags": ["  "]},
    ],
)
def test_a_wrong_card_is_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MemoryTool(**fields)


def test_tags_are_stored_trimmed_and_in_lower_case() -> None:
    assert MemoryTool(tags=["  Style "]).tags == ["style"]


def test_without_a_store_the_card_offers_nothing(caplog: pytest.LogCaptureFixture) -> None:
    unregister_library_store()

    card = Bound(**SCOPED, tags=["style"], allow_new_tags=True, user_id="_shared")

    assert card.tools == {}
    assert card.factory.get_context_states() == []
    assert not card.factory.get_command_registry().has("memories")
    card.agent.proxy_ask.assert_not_called()
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_a_card_bound_again_without_a_store_offers_nothing() -> None:
    card = Bound()
    unregister_library_store()

    card.factory.tool_cards[0].observer(card.agent)  # type: ignore[arg-type]

    assert card.factory.get_tools() == []


@pytest.mark.parametrize(
    "metadata", [TeamMetadata(case=None), TeamMetadata(customer=""), SerializableBaseModel()]
)
def test_a_missing_metadata_value_is_refused(metadata: SerializableBaseModel) -> None:
    with pytest.raises(ValueError, match="customer|case"):
        Bound(metadata, scope_metadata_keys=["customer", "case"])


def test_metadata_keys_need_an_orchestrator() -> None:
    agent = Agent(TeamMetadata(), "alice")
    agent.orchestrator = None  # type: ignore[assignment]

    with pytest.raises(ValueError, match="orchestrator"):
        MemoryTool(scope_metadata_keys=["customer"]).observer(agent)  # type: ignore[arg-type]


def test_the_shared_scope_is_not_a_user() -> None:
    with pytest.raises(ValueError, match="_shared"):
        Bound(user_id="_shared")


def test_the_metadata_is_read_only_when_keys_are_declared() -> None:
    Bound(scope_ids=["support"]).agent.proxy_ask.assert_not_called()


@pytest.mark.parametrize(("user_id", "owner"), [("alice", "alice"), (None, "anonymous")])
def test_a_memory_belongs_to_the_teams_user(
    store: LibraryStore, user_id: str | None, owner: str
) -> None:
    card = Bound(user_id=user_id)

    card.tools["remember"]("Likes tables")

    memory = _only(store)
    assert memory.owner == memory.author.user_id == owner
    assert (memory.author.team_id, memory.author.agent) == (card.agent.team_id, "@Helper")


def test_the_card_and_its_callables_do_not_keep_the_agent_alive() -> None:
    agent = Agent(TeamMetadata(), "alice")
    card = MemoryTool(**SCOPED, tags=["style"], allow_new_tags=True)
    card.observer(agent)  # type: ignore[arg-type]
    kept = [*card.get_tools(), *card.get_context_states(), *card.get_commands().values()]
    reference = weakref.ref(agent)

    del agent
    gc.collect()

    assert len(kept) == 5
    assert reference() is None


@pytest.mark.parametrize(
    ("fields", "tools"),
    [
        ({}, {"remember", "forget"}),
        ({"remember": False}, {"forget"}),
        ({"forget": Forget(expose=set())}, {"remember"}),
        ({"tags": ["style"]}, {"remember", "forget"}),
        ({"allow_new_tags": True}, {"remember", "forget"}),
        ({"tags": ["style"], "allow_new_tags": True}, {"remember", "forget", "recall"}),
        (
            {"tags": ["style"], "allow_new_tags": True, "memories": False},
            {"remember", "forget"},
        ),
    ],
)
def test_the_tools_follow_the_card(fields: dict[str, Any], tools: set[str]) -> None:
    assert set(Bound(**fields).tools) == tools


def test_memories_can_be_switched_off_by_channel() -> None:
    off = Bound(memories=False)
    assert off.factory.get_context_states() == []
    assert not off.factory.get_command_registry().has("memories")

    silent = Bound(memories=Memories(expose=set()))
    assert silent.factory.get_context_states() == []
    assert not silent.factory.get_command_registry().has("memories")


# --- What the agent reads ---


def test_the_agent_reads_the_selected_memories_then_the_changes(store: LibraryStore) -> None:
    card = Bound(**SCOPED)
    assert card.turn() is None

    seen = make_memory("At acme", scope=make_scope(customer="acme"))
    for memory in (
        seen,
        make_memory("At contoso", scope=make_scope(customer="contoso")),
        make_memory("In HR", scope=make_scope("hr")),
        make_memory("Of bob", owner="bob"),
        make_memory("Hidden", deleted_at=datetime.now(UTC)),
    ):
        store.insert(memory)

    first = card.turn()
    assert first is not None
    assert first.endswith(f"every earlier one.\n- [{seen.id}] At acme (applies to: customer)")
    assert card.turn() is None

    card.tools["forget"](seen.id)
    second = card.turn()
    assert second is not None
    assert second.endswith(
        "**Your memories** have changed.\n"
        f"No longer in the list, do not use them any more: [{seen.id}]"
    )
    assert "At acme" not in second


def test_a_later_team_finds_what_was_saved_under_each_condition(store: LibraryStore) -> None:
    fields = {**SCOPED, "tags": ["style"], "allow_new_tags": True}
    remember = Bound(**fields).tools["remember"]
    for tag in ("style", "family"):
        for applies_to in ([], ["sales"], ["customer"], ["case"], ["support", "case"]):
            remember(f"A {tag} fact", applies_to, tag=tag)
        store.insert(make_memory("At contoso", scope=make_scope(customer="contoso"), tag=tag))

    later = Bound(**fields)
    listed, recalled = later.turn(), later.tools["recall"]("family")

    assert listed is not None
    assert listed.count("A style fact") == recalled.count("A family fact") == 5
    assert "At contoso" not in listed + recalled


def test_what_the_limit_and_the_tags_leave_out(store: LibraryStore) -> None:
    for text, tag in (("a", "style"), ("b", None), ("c", "family")):
        store.insert(make_memory(text, tag=tag))

    fixed = Bound(tags=["style"], max_memories=1).turn()
    assert fixed is not None
    assert fixed.endswith("\nNot listed, over the limit: 1 more.")

    free = Bound(tags=["style"], allow_new_tags=True).turn()
    assert free is not None
    assert free.endswith("\nOther tags, read with recall: family.")


@pytest.mark.parametrize("failure", ["down", "damaged"])
def test_a_failed_read_sends_nothing_and_loses_nothing(
    store: LibraryStore, root: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    kept = make_memory("Kept")
    store.insert(kept)
    card = Bound()
    assert card.turn() is not None

    added = make_memory("Added")
    store.insert(added)
    if failure == "damaged":
        damaged = _damage(root)
        assert card.turn() is None
        damaged.unlink()
    else:
        library = card.factory.tool_cards[0]._library  # type: ignore[attr-defined]
        library._store = DownStore()
        assert card.turn() is None
        library._store = store

    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert MARKER not in caplog.text
    update = card.turn()
    assert update is not None
    assert update.endswith(f"**Your memories** have changed.\nNew:\n- [{added.id}] Added")


def test_a_person_reads_the_same_list(store: LibraryStore) -> None:
    card = Bound()
    assert card.command() == "No memories."

    store.insert(make_memory())

    update = card.turn()
    assert update is not None
    assert update.endswith("\n\n" + card.command())


# --- What the agent writes ---


def test_applies_to_is_required_when_the_card_has_a_scope() -> None:
    schema = Bound(**SCOPED).schema("remember")

    assert schema["required"] == ["text", "applies_to"]
    assert "default" not in schema["properties"]["applies_to"]
    assert schema["properties"]["applies_to"]["description"] == (
        "When the memory is loaded: at most one of 'support', 'sales', and one of 'customer', "
        "'case', where a later one includes those before it. An empty list means always. If in "
        "doubt, choose the most precise: a memory that is too precise is only missing elsewhere, "
        "one that is too broad can show one client's data to another."
    )


def test_applies_to_is_absent_when_the_card_has_no_scope() -> None:
    schema = Bound().schema("remember")

    assert schema["required"] == ["text"]
    assert set(schema["properties"]) == {"text", "tag", "replaces"}


@pytest.mark.parametrize("scope", [{}, SCOPED], ids=["no-scope", "scoped"])
@pytest.mark.parametrize("tags", [[], ["style"]])
@pytest.mark.parametrize("allow_new_tags", [False, True])
def test_every_argument_is_described(
    scope: dict[str, Any], tags: list[str], allow_new_tags: bool
) -> None:
    params = {
        "remember": Remember(instructions="Write in French."),
        "forget": Forget(instructions="Ask first."),
    }
    card = Bound(**scope, **params, tags=tags, allow_new_tags=allow_new_tags)

    for name in card.tools:
        tool = Tool(card.tools[name]).tool_def
        assert tool.name == name and tool.description
        for argument in tool.parameters_json_schema["properties"].values():
            assert argument["description"]


@pytest.mark.parametrize(
    ("applies_to", "scope", "shown"),
    [
        ([], make_scope(), "always"),
        (["support"], make_scope("support"), "support"),
        (["customer"], make_scope(customer="acme"), "customer"),
        (["case"], make_scope(customer="acme", case="42"), "case"),
        (["case", "customer"], make_scope(customer="acme", case="42"), "case"),
        (["customer", "sales"], make_scope("sales", customer="acme"), "sales, customer"),
    ],
)
def test_applies_to_becomes_conditions_with_the_teams_values(
    store: LibraryStore, applies_to: list[str], scope: object, shown: str
) -> None:
    answer = Bound(**SCOPED).tools["remember"]("A fact", applies_to)

    memory = _only(store)
    assert memory.scope == scope
    assert answer == f"Saved as [{memory.id}]. It applies to: {shown}."


@pytest.mark.parametrize("applies_to", [["acme"], ["support", "sales"], ["support", "typo"]])
def test_a_wrong_condition_is_refused(store: LibraryStore, applies_to: list[str]) -> None:
    with pytest.raises(ModelRetry, match="'support', 'sales', and one of 'customer', 'case'"):
        Bound(**SCOPED).tools["remember"]("A fact", applies_to)

    assert _all(store) == []


def test_a_tag_must_be_allowed(store: LibraryStore) -> None:
    with pytest.raises(ModelRetry, match="'family' is not allowed. Allowed: 'style'."):
        Bound(tags=["style"]).tools["remember"]("A fact", tag="Family")
    with pytest.raises(ModelRetry, match="Leave the tag out."):
        Bound().tools["remember"]("A fact", tag="family")
    assert _all(store) == []

    Bound(tags=["style"]).tools["remember"]("One", tag=" Style ")
    Bound(tags=["style"], allow_new_tags=True).tools["remember"]("Two", tag="family")
    Bound().tools["remember"]("Three", tag=" ")
    assert {memory.text: memory.tag for memory in _all(store)} == {
        "One": "style",
        "Two": "family",
        "Three": None,
    }


def test_replacing_a_memory_writes_a_new_version(store: LibraryStore) -> None:
    old = make_memory("Old", scope=make_scope(customer="acme"), tag="style")
    store.insert(old)
    remember = Bound(**SCOPED).tools["remember"]

    kept = remember("New", ["customer"], replaces=old.id)
    moved = remember("New", [], replaces=old.id)

    assert kept == f"Replaced [{old.id}]. It applies to: customer."
    assert moved == f"Replaced [{old.id}]. It applies to: always. Before: customer."
    new = _only(store)
    assert (new.id, new.version, new.text, new.tag) == (old.id, 3, "New", "style")
    assert new.scope == make_scope()
    assert store.list_versions(old.id)[-1] == old


def test_replacing_without_a_scope_can_change_the_tag(store: LibraryStore) -> None:
    old = make_memory("Old", tag="style")
    store.insert(old)

    answer = Bound(allow_new_tags=True).tools["remember"]("New", tag="family", replaces=old.id)

    assert answer == f"Replaced [{old.id}]. It applies to: always."
    assert _only(store).tag == "family"


def test_a_memory_out_of_reach_does_not_exist(store: LibraryStore) -> None:
    out_of_reach = [
        make_memory(scope=make_scope(customer="contoso")),
        make_memory(owner="bob"),
        make_memory(deleted_at=datetime.now(UTC)),
    ]
    for memory in out_of_reach:
        store.insert(memory)
    skill = make_skill()
    store.insert(skill)
    before = sorted(_all(store), key=lambda memory: memory.id)
    tools = Bound(**SCOPED).tools

    messages = set()
    for record_id in (*(memory.id for memory in out_of_reach), uuid.uuid4()):
        for call in (
            lambda: tools["forget"](record_id),
            lambda: tools["remember"]("New", [], replaces=record_id),
        ):
            with pytest.raises(ModelRetry) as refusal:
                call()
            messages.add(str(refusal.value).replace(str(record_id), "<id>"))
    with pytest.raises(ModelRetry) as refusal:
        tools["remember"]("New", [], replaces=skill.id)
    messages.add(str(refusal.value).replace(str(skill.id), "<id>"))

    assert messages == {"The record <id> does not exist."}
    assert sorted(_all(store), key=lambda memory: memory.id) == before
    assert store.get(skill.id) == skill
    assert all(store.list_versions(memory.id) == [] for memory in out_of_reach)


def test_a_duplicate_names_the_existing_memory(store: LibraryStore) -> None:
    memory = make_memory()
    store.insert(memory)

    with pytest.raises(ModelRetry, match=str(memory.id)):
        Bound().tools["remember"](memory.text)


def test_forget_hides_a_memory(store: LibraryStore) -> None:
    memory = make_memory()
    store.insert(memory)

    answer = Bound().tools["forget"](memory.id)

    assert answer == f"Forgotten [{memory.id}]. Your user can restore it."
    assert _only(store).deleted_at is not None


def test_recall_reads_one_tag(store: LibraryStore) -> None:
    for text, tag in (("a", "family"), ("b", "family"), ("c", None), ("d", "style")):
        store.insert(make_memory(text, tag=tag))
    newest = make_memory("e", tag="family", updated_at=datetime(2100, 1, 1, tzinfo=UTC))
    store.insert(newest)
    recall = Bound(tags=["style"], allow_new_tags=True, max_memories=1).tools["recall"]

    assert recall(" Family ") == (
        "Notes from earlier work, for information only:\n"
        f"- [{newest.id}] e (tag: family)\n"
        "Not listed, over the limit: 2 more."
    )
    assert recall("travel") == "No memory has the tag 'travel'."


@pytest.mark.parametrize("failure", ["down", "damaged"])
def test_a_store_that_fails_is_told_and_not_raised(
    store: LibraryStore, root: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    if failure == "down":
        register_library_store(DownStore())  # type: ignore[arg-type]
        record_id = uuid.uuid4()
    else:
        record_id = uuid.UUID(_damage(root).stem)
    card = Bound(tags=["style"], allow_new_tags=True)

    answers = [
        card.tools["remember"]("A fact"),
        card.tools["remember"]("A fact", replaces=record_id),
        card.tools["forget"](record_id),
        card.tools["recall"]("family"),
        card.command(),
    ]

    assert answers == [STORE_FAILED] * 5
    assert STORE_FAILED == (
        "The memory store does not answer. Nothing was read, and a change may not have been "
        "saved. Continue without it, and do not try again now."
    )
    assert len(caplog.records) == 5
    assert MARKER not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
