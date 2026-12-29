"""The edits of ``update_skill``, and the difference they make. Pure functions."""

from __future__ import annotations

import re
from difflib import unified_diff

from pydantic import BaseModel, ConfigDict, Field

from akgentic.tool.core.edit import EditItem, EditMatcher, substitute_edit
from akgentic.tool.errors import RetriableError

MAX_DIFFERENCE = 4_000


# No docstring here: the model would read it.
class SkillEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    old_string: str = Field(min_length=1)  # an empty one inserts at the start
    new_string: str
    replace_all: bool = False


def apply_edits(content: str, edits: list[SkillEdit]) -> str:
    """Apply each edit to the result of the one before.

    Raises:
        RetriableError: If an ``old_string`` is absent, or is there several times without
            ``replace_all``.
    """
    for number, edit in enumerate(edits, start=1):
        # The lookahead also counts the places that overlap.
        places = len(re.findall(f"(?={re.escape(edit.old_string)})", content))
        if places > 1 and not edit.replace_all:
            raise RetriableError(
                f"Edit {number}: its old_string is {places} times in the skill, so nothing was "
                "saved. Copy more of the text around it, or set replace_all."
            )
        item = EditItem(path="", **edit.model_dump())
        edited = substitute_edit(EditMatcher(), content, item, exact_only=True)
        if edited is None:
            raise RetriableError(
                f"Edit {number}: its old_string is not in the skill, so nothing was saved. Open "
                "the skill again and copy the text exactly."
            )
        content = edited
    return content


def difference(before: str, after: str) -> str:
    """Return the unified diff, without its two file lines. It is empty for equal texts."""
    lines = list(unified_diff(before.split("\n"), after.split("\n"), lineterm=""))
    text = "\n".join(lines[2:])
    left_out = len(text) - MAX_DIFFERENCE
    return f"{text[:MAX_DIFFERENCE]}\n({left_out} more characters)" if left_out > 0 else text
