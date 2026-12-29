"""``SkillTool`` on a YAML store, as an agent and a person use it."""

from __future__ import annotations

import gc
import logging
import uuid
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from akgentic.core.utils import SerializableBaseModel
from pydantic import ValidationError
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai import ModelRetry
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
    register_library_store,
    unregister_library_store,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from akgentic.tool.skill import SkillEntry, SkillMenu, Skills, SkillTool, UseSkill
from akgentic.tool.skill.tool import MENU_HEADER, STORE_FAILED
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

    def refusal(self, name: str) -> str:
        with pytest.raises(ModelRetry) as refusal:
            self.tools["use_skill"](name)
        return str(refusal.value)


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
    fields: dict[str, Any] = {**SCOPED, "skills": False, "use_skill": False, "param": OWN_LIST}

    # A binding to the store would refuse this user.
    card = Bound(**fields, user_id="_shared")
    unregister_library_store()
    without_store = Bound(**fields)

    menu = f"{MENU_HEADER}\nown — Its own."
    for bound in (card, without_store):
        assert bound.prompts() == [menu]
        assert bound.command() == menu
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

    card = Bound(param=False)

    assert (card.prompts(), card.tools, card.has_command()) == ([], {}, False)
    assert card.factory.get_context_states() == []
    assert caplog.records == []


@pytest.mark.parametrize("param", [True, Skills()])
def test_without_a_store_only_an_empty_prompt_is_left(
    param: Skills | bool, caplog: pytest.LogCaptureFixture
) -> None:
    unregister_library_store()

    card = Bound(**SCOPED, param=param, user_id="_shared")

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
    card = SkillTool(**SCOPED)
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

    assert len(kept) == 4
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
