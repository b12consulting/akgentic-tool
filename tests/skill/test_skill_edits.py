"""The edits of a skill and their difference, on texts only."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from akgentic.tool.errors import RetriableError
from akgentic.tool.skill.edits import SkillEdit, apply_edits, difference

ABSENT = (
    "Edit {}: its old_string is not in the skill, so nothing was saved. Open the skill again and "
    "copy the text exactly."
)
SEVERAL = (
    "Edit {}: its old_string is {} times in the skill, so nothing was saved. Copy more of the text "
    "around it, or set replace_all."
)


def _edit(old: str, new: str, replace_all: bool = False) -> SkillEdit:
    return SkillEdit(old_string=old, new_string=new, replace_all=replace_all)


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        ([], "a b a"),
        ([_edit("b", "c"), _edit("a c", "d")], "d a"),
        ([_edit("a", "aa", replace_all=True)], "aa b aa"),
        ([_edit(" b", "")], "a a"),
    ],
    ids=["none", "in-order", "replace-all", "removal"],
)
def test_the_edits_apply_in_order(edits: list[SkillEdit], expected: str) -> None:
    assert apply_edits("a b a", edits) == expected


@pytest.mark.parametrize(
    ("content", "edits", "message"),
    [
        ("a b", [_edit("a", "c"), _edit("a", "d")], ABSENT.format(2)),
        ("a b", [_edit("c", "d", replace_all=True)], ABSENT.format(1)),
        ("  1. Check\n", [_edit("1.  Check", "2. Check")], ABSENT.format(1)),
        ("a b a a", [_edit("a", "c")], SEVERAL.format(1, 3)),
        ("- x\n- x\n- x\n", [_edit("- x\n- x\n", "")], SEVERAL.format(1, 2)),
    ],
    ids=["absent", "absent-everywhere", "approximate", "several", "overlapping"],
)
def test_a_text_that_is_absent_or_repeated_is_refused(
    content: str, edits: list[SkillEdit], message: str
) -> None:
    with pytest.raises(RetriableError) as refusal:
        apply_edits(content, edits)

    assert str(refusal.value) == message


def test_an_empty_text_cannot_be_replaced() -> None:
    with pytest.raises(ValidationError):
        _edit("", "a")


def test_the_difference_is_cut_and_the_rest_is_counted() -> None:
    assert difference("a\nb", "a\nb") == ""
    assert difference("a\nb", "a\nc") == "@@ -1,2 +1,2 @@\n a\n-b\n+c"
    assert difference("a", "a\n") == "@@ -1 +1,2 @@\n a\n+"

    whole = "@@ -1 +1 @@\n-a\n+" + "b" * 5000
    assert difference("a", "b" * 5000) == (f"{whole[:4000]}\n({len(whole) - 4000} more characters)")
