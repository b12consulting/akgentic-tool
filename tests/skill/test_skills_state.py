"""What the model reads about its skills, word for word."""

from __future__ import annotations

import uuid

import pytest

from akgentic.tool.library import SkillSelection
from akgentic.tool.skill.state import SkillRow, SkillsState
from tests.library.conftest import make_skill

REFUND, ESCALATION = (
    SkillRow(name=name, description=description, id=uuid.UUID(int=n), version=1)
    for n, (name, description) in enumerate(
        [("refund", "How refunds are approved."), ("escalation", "When to call a person.")]
    )
)


def _state(*skills: SkillRow, left_out: int = 0) -> SkillsState:
    return SkillsState(skills=list(skills), left_out=left_out)


def test_the_full_list() -> None:
    assert _state(REFUND, ESCALATION, left_out=4).render_full() == (
        "**Your skills.** This list replaces every earlier one.\n"
        "- refund — How refunds are approved.\n"
        "- escalation — When to call a person.\n"
        "Not listed, over the limit: 4 more."
    )
    assert _state().render_full() == ""


def test_each_kind_of_change() -> None:
    report = SkillRow(name="report", description="A report.", id=uuid.uuid4(), version=1)
    corrected = REFUND.model_copy(update={"description": "Who approves.", "version": 2})

    after = _state(report, corrected, left_out=5)

    assert after.render_delta(_state(REFUND, ESCALATION, left_out=4)) == (
        "**Your skills** have changed.\n"
        "New:\n"
        "- report — A report.\n"
        "Changed. If you have opened one, open it again before you use it:\n"
        "- refund — Who approves.\n"
        "No longer in the list. Open one again before you use it, and stop using it if it does not "
        "open: escalation\n"
        "Not listed, over the limit: 5 more."
    )


@pytest.mark.parametrize("change", [{"version": 2}, {"id": uuid.uuid4()}])
def test_a_new_content_or_another_record_is_a_change(change: dict[str, object]) -> None:
    after = _state(REFUND.model_copy(update=change), ESCALATION)

    assert after.render_delta(_state(REFUND, ESCALATION)) == (
        "**Your skills** have changed.\n"
        "Changed. If you have opened one, open it again before you use it:\n"
        "- refund — How refunds are approved."
    )


def test_a_change_says_only_what_differs() -> None:
    before = _state(REFUND, ESCALATION, left_out=4)

    assert _state(left_out=4).render_delta(before) == (
        "**Your skills** have changed.\n"
        "No longer in the list. Open one again before you use it, and stop using it if it does not "
        "open: refund, escalation"
    )
    assert _state(REFUND, ESCALATION).render_delta(before) == (
        "**Your skills** have changed.\nNot listed, over the limit: 0 more."
    )
    assert _state(ESCALATION, REFUND, left_out=4).render_delta(before) is None


def test_a_state_reads_back_as_it_was_saved() -> None:
    skill = make_skill(version=3)
    state = SkillsState.of(SkillSelection(skills=[skill], left_out=4))

    read = SkillsState.model_validate_json(state.model_dump_json())

    assert (read.skills[0].id, read.skills[0].version) == (skill.id, 3)
    assert read == state
    assert state.render_delta(read) is None
