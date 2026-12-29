"""``SkillTool`` on a YAML store, as an agent and a person use it."""

from __future__ import annotations

import gc
import logging
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from akgentic.core.utils import SerializableBaseModel
from pydantic import ValidationError
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai import ModelRetry, Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel

from akgentic.tool.core import TOOL_CALL, ToolFactory
from akgentic.tool.library import (
    Library,
    LibraryStore,
    Scope,
    SkillRecord,
    register_library_store,
    unregister_library_store,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from akgentic.tool.skill import (
    CreateSkill,
    SkillEntry,
    SkillMenu,
    Skills,
    SkillTool,
    UpdateSkill,
    UseSkill,
)
from akgentic.tool.skill.edits import SkillEdit
from akgentic.tool.skill.tool import MENU_HEADER, STORE_FAILED, WRITE_FAILED
from tests.library.conftest import (
    MARKER,
    Agent,
    DownStore,
    TeamMetadata,
    make_caller,
    make_scope,
    make_skill,
)

SCOPED = {"scope_ids": ["support", "sales"], "scope_metadata_keys": ["customer", "case"]}
WRITING = {"create_skill": True, "update_skill": True}
OWN_LIST = Skills(skills=[SkillEntry(name="own", description="Its own.", content="Own text")])

SAVED_CARD = {
    "param": {
        "instructions": "Be brief.",
        "expose": ["command", "system_prompt", "tool_call"],
        "skills": [
            {
                "name": "refund",
                "description": "How refunds are approved.",
                "content": "Check the order.",
                "__model__": "akgentic.tool.skill.tool.SkillEntry",
            }
        ],
        "__model__": "akgentic.tool.skill.tool.Skills",
    },
    "__model__": "akgentic.tool.skill.tool.SkillTool",
}
"""Saved before the card read a store."""


class Bound:
    """A card bound to an agent, with what the agent gets from it."""

    def __init__(
        self,
        metadata: SerializableBaseModel | None = None,
        user_id: str | None = "alice",
        **fields: Any,
    ) -> None:
        self.agent = Agent(metadata or TeamMetadata(), user_id)
        self.card = SkillTool(**fields)
        self.factory = ToolFactory([self.card], self.agent, ModelRetry)  # type: ignore[arg-type]
        self.tools: dict[str, Callable[..., str]] = {
            tool.__name__: tool for tool in self.factory.get_tools()
        }
        self.updater = self.factory.get_context_updater()
        self.history: list[ModelMessage] = []

    def prompts(self) -> list[str]:
        return [prompt() for prompt in self.factory.get_system_prompts()]

    def turn(self) -> str | None:
        """Return what the agent's next turn adds to the conversation."""
        update = self.updater.compose_update(self.history)
        if update is not None:
            self.history.append(ModelRequest(parts=[UserPromptPart(content=update)]))
        return update

    def has_command(self) -> bool:
        return self.factory.get_command_registry().has("skills")

    def command(self) -> str:
        return str(self.factory.get_command_registry().dispatch("/skills"))

    def refusal(self, *arguments: object, tool: str = "use_skill") -> str:
        with pytest.raises(ModelRetry) as refusal:
            self.tools[tool](*arguments)
        return str(refusal.value)

    def schema(self, tool: str) -> Mapping[str, Any]:
        return Tool(self.tools[tool]).tool_def.parameters_json_schema


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "library"


@pytest.fixture(autouse=True)
def store(root: Path) -> Iterator[LibraryStore]:
    store = YamlLibraryStore(root)
    register_library_store(store)
    yield store
    unregister_library_store()


def _damage(root: Path) -> Path:
    path = root / "skills" / f"{uuid.uuid4()}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"content: [{MARKER}", encoding="utf-8")
    return path


# --- Which card reads what ---


@pytest.mark.parametrize(
    "fields",
    [
        {"scope_ids": ["support", "support"]},
        {"scope_metadata_keys": ["customer", "customer"]},
        {"scope_ids": ["customer"], "scope_metadata_keys": ["customer"]},
        {"scope_ids": ["a/b"]},
        {"scope_ids": ["support\n"]},
        {"scope_ids": [""]},
        {"max_skills": 0},
    ],
)
def test_a_wrong_card_is_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SkillTool(**fields)


def test_a_card_with_its_own_list_never_uses_the_store(
    store: LibraryStore, caplog: pytest.LogCaptureFixture
) -> None:
    store.insert(make_skill())
    fields: dict[str, Any] = {
        **SCOPED,
        **WRITING,
        "skills": False,
        "use_skill": False,
        "param": OWN_LIST,
    }

    # A binding to the store would refuse this user.
    card = Bound(**fields, user_id="_shared")
    unregister_library_store()
    without_store = Bound(**fields)

    menu = f"{MENU_HEADER}\nown — Its own."
    for bound in (card, without_store):
        assert bound.prompts() == [menu]
        assert bound.command() == menu
        assert set(bound.tools) == {"use_skill"}
        assert bound.tools["use_skill"]("own") == "own\n\nOwn text"
        assert bound.refusal("refund") == "Unknown skill 'refund'. Available skills: own."
        assert bound.factory.get_context_states() == []
        bound.agent.proxy_ask.assert_not_called()
    assert caplog.records == []


def test_a_card_saved_before_the_store_keeps_its_menu() -> None:
    card = SkillTool.model_validate(SAVED_CARD)

    assert card.get_system_prompts()[0]() == f"{MENU_HEADER}\nrefund — How refunds are approved."
    assert card.get_tools()[0]("refund") == "refund\n\nCheck the order."


def test_a_card_switched_off_offers_nothing(caplog: pytest.LogCaptureFixture) -> None:
    unregister_library_store()

    card = Bound(param=False, **WRITING)

    assert (card.prompts(), card.tools, card.has_command()) == ([], {}, False)
    assert card.factory.get_context_states() == []
    assert caplog.records == []


@pytest.mark.parametrize("param", [True, Skills()])
def test_without_a_store_only_an_empty_prompt_is_left(
    param: Skills | bool, caplog: pytest.LogCaptureFixture
) -> None:
    unregister_library_store()

    card = Bound(**SCOPED, **WRITING, param=param, user_id="_shared")

    assert (card.prompts(), card.tools, card.has_command()) == ([""], {}, False)
    assert card.factory.get_context_states() == []
    card.agent.proxy_ask.assert_not_called()
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


@pytest.mark.parametrize("param", [True, Skills(expose=set())])
def test_a_card_without_a_list_reads_the_store(store: LibraryStore, param: Skills | bool) -> None:
    card = Bound(param=param)
    assert card.prompts() == [MENU_HEADER]

    store.insert(make_skill())

    assert card.prompts() == [MENU_HEADER]
    assert card.turn() is not None
    assert set(card.tools) == {"use_skill"}
    assert card.has_command()


@pytest.mark.parametrize(
    ("param", "expected"),
    [(True, MENU_HEADER), (OWN_LIST, f"{MENU_HEADER}\nown — Its own.")],
    ids=["store", "own-list"],
)
@pytest.mark.asyncio
async def test_a_team_saved_with_an_empty_prompt_gets_it_when_resumed(
    param: Skills | bool, expected: str
) -> None:
    """pydantic-ai finds the function of a saved prompt by its name. Under another name, a team
    resumed after its host registers a store would never get the header."""
    empty = SystemPromptPart("", dynamic_ref="SkillTool._menu_factory.<locals>.skills")
    saved = [
        ModelRequest(parts=[empty, UserPromptPart("Hello")]),
        ModelResponse(parts=[TextPart("Hello")]),
    ]
    agent = PydanticAgent(TestModel())
    for prompt in Bound(param=param).factory.get_system_prompts():
        agent.system_prompt(dynamic=True)(prompt)

    messages = (await agent.run("Again", message_history=saved)).all_messages()

    prompts = [
        part for message in messages for part in message.parts if part.part_kind == "system-prompt"
    ]
    assert [part.content for part in prompts] == [expected]


def test_the_skills_can_be_switched_off_by_channel() -> None:
    menu_only = Bound(use_skill=False)
    assert (menu_only.tools, menu_only.has_command()) == ({}, True)

    for skills in (False, SkillMenu(expose=set())):
        card = Bound(skills=skills, use_skill=UseSkill(expose={TOOL_CALL}))
        assert (card.prompts(), set(card.tools), card.has_command()) == ([], {"use_skill"}, False)
        assert card.factory.get_context_states() == []


# --- The binding ---


@pytest.mark.parametrize("user_id", ["", "_shared"])
def test_a_wrong_user_id_is_refused(user_id: str) -> None:
    with pytest.raises(ValueError, match=f"'{user_id}' is not a user"):
        Bound(user_id=user_id)


def test_a_missing_metadata_value_is_refused_and_leaves_nothing_behind() -> None:
    card = Bound(**SCOPED).card

    with pytest.raises(ValueError, match="case"):
        card.observer(Agent(TeamMetadata(case=None), "alice"))  # type: ignore[arg-type]

    assert card.get_tools() == []


def test_the_metadata_is_read_only_when_keys_are_declared() -> None:
    Bound(scope_ids=["support"]).agent.proxy_ask.assert_not_called()


def test_the_card_and_its_callables_do_not_keep_the_agent_alive() -> None:
    agent = Agent(TeamMetadata(), "alice")
    card = SkillTool(**SCOPED, **WRITING)
    card.observer(agent)  # type: ignore[arg-type]
    kept = [
        *card.get_system_prompts(),
        *card.get_tools(),
        *card.get_context_states(),
        *card.get_commands().values(),
    ]
    reference = weakref.ref(agent)

    del agent
    gc.collect()

    assert len(kept) == 6
    assert reference() is None


# --- The list ---


def test_the_agent_reads_the_list_then_the_changes(store: LibraryStore) -> None:
    card = Bound(scope_ids=["support"])
    assert card.turn() is None
    assert card.command() == "No skills."

    refund = make_skill()
    store.insert(refund)

    first = card.turn()
    assert first is not None
    assert first.endswith(
        "\n\n**Your skills.** This list replaces every earlier one.\n- refund — How to refund"
    )
    assert first.endswith("\n\n" + card.command())
    assert card.turn() is None

    changed = "open it again before you use it:\n- refund — How to refund"
    corrected = refund.model_copy(update={"content": "New text", "version": 2})
    assert store.update(corrected, expected_version=1)
    assert (card.turn() or "").endswith(changed)

    # A more precise skill takes the name.
    store.insert(make_skill(scope=make_scope("support"), version=2))
    assert (card.turn() or "").endswith(changed)
    assert card.turn() is None


@pytest.mark.parametrize("failure", ["down", "damaged"])
def test_a_failed_read_sends_nothing_and_loses_nothing(
    store: LibraryStore, root: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    store.insert(make_skill("kept"))
    card = Bound()
    assert card.turn() is not None

    store.insert(make_skill("added"))
    if failure == "damaged":
        damaged = _damage(root)
        assert card.turn() is None
        damaged.unlink()
    else:
        assert card.card._access is not None
        library = card.card._access.library
        library._store = DownStore()  # type: ignore[assignment]
        assert card.turn() is None
        library._store = store

    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert MARKER not in caplog.text
    update = card.turn()
    assert update is not None
    assert update.endswith("**Your skills** have changed.\nNew:\n- added — How to refund")


# --- Opening a skill ---


def test_a_skill_over_the_limit_is_opened_too(store: LibraryStore) -> None:
    store.insert(make_skill("common", content="Common text"))
    store.insert(make_skill("precise", scope=make_scope("support")))
    card = Bound(scope_ids=["support"], max_skills=1)

    listed = card.turn()

    assert listed is not None
    assert listed.endswith("\n- precise — How to refund\nNot listed, over the limit: 1 more.")
    assert card.tools["use_skill"]("common") == "common\n\nCommon text"
    assert card.refusal("typo") == "No skill is named 'typo'. Your skills: precise."


def test_the_most_precise_skill_is_opened_with_its_current_content(store: LibraryStore) -> None:
    store.insert(make_skill(content="For all"))
    precise = make_skill(content="For acme", scope=make_scope(customer="acme"))
    store.insert(precise)
    card = Bound(**SCOPED)
    assert card.tools["use_skill"]("refund") == "refund\n\nFor acme"

    corrected = precise.model_copy(update={"content": "Corrected", "version": 2})
    assert store.update(corrected, expected_version=1)

    assert card.tools["use_skill"]("refund") == "refund\n\nCorrected"


def test_a_skill_out_of_reach_does_not_exist(store: LibraryStore) -> None:
    card = Bound(**SCOPED)
    assert card.refusal("missing") == "No skill is named 'missing'. You have none."

    store.insert(make_skill("contoso", scope=make_scope(customer="contoso")))
    store.insert(make_skill("bob", owner="bob"))
    store.insert(make_skill("shared", owner="_shared"))

    refusals = {
        card.refusal(name).replace(name, "<name>") for name in ("contoso", "bob", "missing")
    }

    assert refusals == {"No skill is named '<name>'. Your skills: shared."}


@pytest.mark.parametrize(
    ("scope", "fields"),
    [
        (make_scope(), {}),
        (make_scope("sales"), {"scope_ids": ["sales"]}),
        (make_scope(customer="acme"), {"scope_metadata_keys": ["customer"]}),
        (make_scope(customer="acme", case="42"), {"scope_metadata_keys": ["customer", "case"]}),
        (make_scope("sales", customer="acme"), SCOPED),
    ],
    ids=["common", "scope-id", "first-key", "both-keys", "scope-id-and-key"],
)
def test_a_skill_reaches_the_teams_that_meet_its_condition(
    store: LibraryStore, scope: Scope, fields: dict[str, Any]
) -> None:
    Library(store).create(make_skill(scope=scope), make_caller())

    for card in (Bound(**fields), Bound(**SCOPED)):
        assert "- refund — How to refund" in (card.turn() or "")
        assert card.tools["use_skill"]("refund") == "refund\n\n1. Check the order"

    if scope != make_scope():
        contoso = TeamMetadata(customer="contoso")
        outside = Bound(contoso, scope_ids=["hr"], scope_metadata_keys=["customer", "case"])
        assert outside.turn() is None
        assert outside.refusal("refund").endswith("You have none.")


@pytest.mark.parametrize("failure", ["down", "damaged"])
def test_a_store_that_fails_is_told_and_not_raised(
    root: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    if failure == "down":
        register_library_store(DownStore())  # type: ignore[arg-type]
    else:
        _damage(root)
    card = Bound()

    assert [card.tools["use_skill"]("refund"), card.command()] == [STORE_FAILED] * 2
    assert STORE_FAILED == (
        "The skill library does not answer, so nothing was read. Continue without it, and do not "
        "try again now."
    )
    assert len(caplog.records) == 2
    assert MARKER not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


# --- Creating a skill ---

NEW = ("How to refund", "1. Check the order")


def _skills(store: LibraryStore, *owners: str) -> list[SkillRecord]:
    records = [store.get(found.id) for found in store.find_skills(owners=owners or ("alice",))]
    return [record for record in records if isinstance(record, SkillRecord)]


def _edit(old: str, new: str) -> SkillEdit:
    return SkillEdit(old_string=old, new_string=new)


@pytest.mark.parametrize(
    ("fields", "tools"),
    [
        ({"create_skill": True}, {"use_skill", "create_skill"}),
        ({"update_skill": UpdateSkill()}, {"use_skill", "update_skill"}),
        ({"create_skill": CreateSkill(expose=set())}, {"use_skill"}),
    ],
)
def test_each_writing_tool_is_switched_on_alone(fields: dict[str, Any], tools: set[str]) -> None:
    assert set(Bound(**fields).tools) == tools


def test_applies_to_is_in_the_schema_of_a_card_with_a_scope_only() -> None:
    schema = Bound(**SCOPED, **WRITING).schema("create_skill")

    assert schema["required"] == ["name", "description", "content", "applies_to"]
    assert schema["properties"]["applies_to"]["description"].startswith(
        "When the skill applies: at most one of 'support', 'sales', and at most one of "
        "'customer', 'case', where a later one includes those before it."
    )
    for card in (Bound(**SCOPED, **WRITING), Bound(**WRITING)):
        for tool in ("create_skill", "update_skill"):
            for argument in card.schema(tool)["properties"].values():
                assert argument["description"]
    assert set(Bound(**WRITING).schema("create_skill")["properties"]) == {
        "name",
        "description",
        "content",
    }


@pytest.mark.parametrize(
    ("applies_to", "scope", "shown"),
    [
        ([], make_scope(), "always"),
        (["sales"], make_scope("sales"), "sales"),
        (["customer"], make_scope(customer="acme"), "customer"),
        (["case"], make_scope(customer="acme", case="42"), "case"),
        (["customer", "sales"], make_scope("sales", customer="acme"), "sales, customer"),
    ],
)
def test_a_created_skill_reaches_the_teams_that_meet_its_condition(
    store: LibraryStore, applies_to: list[str], scope: Scope, shown: str
) -> None:
    created = Bound(**SCOPED, **WRITING).tools["create_skill"](" refund ", *NEW, applies_to)

    assert created == f"Created 'refund'. It applies to: {shown}."
    (skill,) = _skills(store)
    assert (skill.owner, skill.scope, skill.author.agent) == ("alice", scope, "@Helper")
    later = Bound(**SCOPED)
    assert "- refund — How to refund" in (later.turn() or "")
    assert later.tools["use_skill"]("refund") == "refund\n\n1. Check the order"
    if applies_to:
        contoso = TeamMetadata(customer="contoso")
        outside = Bound(contoso, scope_ids=["hr"], scope_metadata_keys=["customer", "case"])
        assert outside.turn() is None
        assert outside.refusal("refund").endswith("You have none.")


def test_a_card_without_a_scope_creates_a_common_skill(store: LibraryStore) -> None:
    created = Bound(**WRITING).tools["create_skill"]("refund", *NEW)

    assert created == "Created 'refund'. It applies to: always."
    assert _skills(store)[0].scope == make_scope()


@pytest.mark.parametrize("owner", ["alice", "_shared"])
@pytest.mark.parametrize("hidden", [False, True])
def test_a_name_used_under_the_same_conditions_is_refused(
    store: LibraryStore, owner: str, hidden: bool
) -> None:
    store.insert(make_skill(owner=owner))
    if hidden:
        store.insert(make_skill(scope=make_scope(customer="acme")))
    before = _skills(store, "alice", "_shared")

    refusal = Bound(**SCOPED, **WRITING).refusal("refund ", *NEW, [], tool="create_skill")

    advice = "Choose" if hidden else "Change that skill instead, or choose"
    assert refusal == (f"A skill named 'refund' already applies to: always. {advice} another name.")
    assert _skills(store, "alice", "_shared") == before


def test_a_name_used_under_other_conditions_says_which_skill_is_opened(
    store: LibraryStore,
) -> None:
    store.insert(make_skill(owner="_shared"))
    create = Bound(**SCOPED, **WRITING).tools["create_skill"]

    assert create("refund", *NEW, ["customer"]) == (
        "Created 'refund'. It applies to: customer. It hides the one that applies to: always."
    )
    assert create("refund", *NEW, ["support"]) == (
        "Created 'refund'. It applies to: support. Here, use_skill still opens the one that "
        "applies to: customer."
    )


def test_two_scope_ids_are_equally_precise_and_the_cards_first_one_is_opened(
    store: LibraryStore,
) -> None:
    store.insert(make_skill(scope=make_scope("support")))

    created = Bound(**SCOPED, **WRITING).tools["create_skill"]("refund", *NEW, ["sales"])

    assert created == (
        "Created 'refund'. It applies to: sales. Here, use_skill still opens the one that applies "
        "to: support."
    )


def test_a_wrong_condition_is_refused(store: LibraryStore) -> None:
    refusal = Bound(**SCOPED, **WRITING).refusal("refund", *NEW, ["acme"], tool="create_skill")

    assert refusal == (
        "applies_to accepts at most one of 'support', 'sales', and at most one of 'customer', "
        "'case', where a later one includes those before it."
    )
    assert _skills(store) == []


# --- Updating a skill ---


def test_the_skill_that_is_opened_gets_a_new_version(store: LibraryStore) -> None:
    common = make_skill()
    text = "1. Check the order\n2. Refund within 30 days\n3. Tell the customer"
    precise = make_skill(content=text, scope=make_scope(customer="acme"))
    store.insert(common)
    store.insert(precise)
    card = Bound(**SCOPED, **WRITING)

    answer = card.tools["update_skill"]("refund", [_edit("30 days", "14 days")])

    assert answer == (
        "Updated 'refund'. It applies to: customer.\n"
        "@@ -1,3 +1,3 @@\n"
        " 1. Check the order\n"
        "-2. Refund within 30 days\n"
        "+2. Refund within 14 days\n"
        " 3. Tell the customer"
    )
    updated = store.get(precise.id)
    assert isinstance(updated, SkillRecord)
    assert (updated.version, updated.scope) == (2, precise.scope)
    assert updated.content == text.replace("30", "14")
    assert store.list_versions(precise.id) == [precise]
    assert store.get(common.id) == common
    assert card.refusal("typo", [], tool="update_skill") == card.refusal("typo")


def test_a_shared_skill_gets_a_personal_version(store: LibraryStore) -> None:
    shared = make_skill(owner="_shared", scope=make_scope("support"), version=3)
    store.insert(shared)
    card = Bound(**SCOPED, **WRITING)

    answer = card.tools["update_skill"]("refund", [_edit("order", "invoice")])

    assert answer.startswith(
        "Saved your user's own version of the shared skill 'refund'. It applies to: support.\n@@"
    )
    (own,) = _skills(store)
    assert (own.name, own.scope, own.based_on) == ("refund", shared.scope, 3)
    assert own.content == "1. Check the invoice"
    assert store.get(shared.id) == shared
    assert store.list_versions(shared.id) == []
    assert card.tools["use_skill"]("refund") == "refund\n\n1. Check the invoice"


def test_one_wrong_edit_saves_nothing(store: LibraryStore) -> None:
    skill = make_skill()
    store.insert(skill)
    edits = [_edit("order", "invoice"), _edit("order", "bill")]

    refusal = Bound(**WRITING).refusal("refund", edits, "New", tool="update_skill")

    assert refusal.startswith("Edit 2: its old_string is not in the skill")
    assert store.get(skill.id) == skill
    assert store.list_versions(skill.id) == []


def test_a_description_changes_alone_and_no_change_writes_nothing(store: LibraryStore) -> None:
    skill = make_skill()
    store.insert(skill)
    update = Bound(**WRITING).tools["update_skill"]

    for edits in ([], [_edit("order", "bill"), _edit("bill", "order")]):
        assert update("refund", edits, " How to refund ") == (
            "Nothing to change: 'refund' already reads like this."
        )
    assert store.get(skill.id) == skill

    assert update("refund", [], "Who refunds") == "Updated 'refund'. It applies to: always."
    assert _skills(store)[0].description == "Who refunds"


def test_the_limits_are_checked_on_the_result(store: LibraryStore) -> None:
    store.insert(make_skill())
    card = Bound(**WRITING)
    longer = _edit("order", "x" * 20_000)

    assert "at most 20000 characters" in card.refusal("refund", [longer], tool="update_skill")
    assert _skills(store)[0].version == 1

    card.tools["update_skill"]("refund", [longer, _edit("x" * 20_000, "bill")])
    assert _skills(store)[0].content == "1. Check the bill"


@pytest.mark.parametrize("owner", ["alice", "_shared"])
def test_both_changes_are_kept_when_two_agents_write(
    store: LibraryStore, monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    store.insert(make_skill(owner=owner, content="one two"))
    other, card = Bound(**WRITING), Bound(**WRITING)
    method = "update" if owner == "alice" else "create"
    write = getattr(Library, method)

    def write_second(*args: Any, **kwargs: Any) -> object:
        monkeypatch.setattr(Library, method, write)
        other.tools["update_skill"]("refund", [_edit("one", "1")])
        return write(*args, **kwargs)

    monkeypatch.setattr(Library, method, write_second)
    answer = card.tools["update_skill"]("refund", [_edit("two", "2")])

    assert answer == "Updated 'refund'. It applies to: always.\n@@ -1 +1 @@\n-1 two\n+1 2"
    (skill,) = _skills(store)
    assert skill.content == "1 2"


def test_a_second_conflict_is_refused(store: LibraryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    skill = make_skill(content="text")
    store.insert(skill)
    card = Bound(**WRITING)
    write = Library.update

    def write_second(library: Library, record: SkillRecord, *args: Any, **kwargs: Any) -> object:
        current = store.get(skill.id)
        assert isinstance(current, SkillRecord)
        newer = {"version": current.version + 1, "content": current.content + "."}
        assert store.update(current.model_copy(update=newer), expected_version=current.version)
        return write(library, record, *args, **kwargs)

    monkeypatch.setattr(Library, "update", write_second)

    refusal = card.refusal("refund", [_edit("text", "new")], tool="update_skill")

    assert refusal == "The record changed since it was read. Read it again."
    assert _skills(store)[0].content == "text.."


def test_a_skill_deleted_meanwhile_is_not_brought_back(
    store: LibraryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = make_skill()
    store.insert(skill)
    store.insert(make_skill(owner="_shared"))
    card = Bound(**WRITING)
    write = Library.update

    def write_after_deletion(library: Library, *args: Any, **kwargs: Any) -> object:
        store.remove(skill.id)
        return write(library, *args, **kwargs)

    monkeypatch.setattr(Library, "update", write_after_deletion)

    refusal = card.refusal("refund", [_edit("order", "bill")], tool="update_skill")

    assert refusal == f"The record {skill.id} does not exist."
    assert _skills(store) == []


@pytest.mark.parametrize("failure", ["down", "damaged"])
def test_a_store_that_fails_during_a_write_is_told_and_not_raised(
    root: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    if failure == "down":
        register_library_store(DownStore())  # type: ignore[arg-type]
    else:
        _damage(root)
    tools = Bound(**WRITING).tools

    answers = [tools["create_skill"]("refund", *NEW), tools["update_skill"]("refund", [])]

    assert answers == [WRITE_FAILED] * 2
    assert WRITE_FAILED == (
        "The skill library does not answer, and the change may not have been saved. Continue "
        "without it, and do not try again now."
    )
    assert len(caplog.records) == 2
    assert MARKER not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
