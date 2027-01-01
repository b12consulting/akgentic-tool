"""The skills in an agent's context, sent once and then as changes."""

from __future__ import annotations

import uuid
from typing import Self

from akgentic.core.utils import SerializableBaseModel
from akgentic.tool.core import ContextState
from akgentic.tool.library import SkillSelection


class SkillRow(SerializableBaseModel):
    """One skill of the list. ``id`` and ``version`` are not shown: they tell a new content."""

    name: str
    description: str
    id: uuid.UUID
    version: int

    def render(self) -> str:
        """Return the line of the list."""
        return f"- {self.name} — {self.description}"


class SkillsState(ContextState):
    """The skills an agent can open. ``left_out`` counts those over the limit."""

    skills: list[SkillRow]
    left_out: int

    @classmethod
    def of(cls, selection: SkillSelection) -> Self:
        """Build the state of *selection*."""
        rows = [
            SkillRow(
                name=skill.name, description=skill.description, id=skill.id, version=skill.version
            )
            for skill in selection.skills
        ]
        return cls(skills=rows, left_out=selection.left_out)

    def render_full(self) -> str:
        """Return the whole list, or ``""`` when there is nothing to say."""
        if not self.skills:
            return ""
        lines = [row.render() for row in self.skills]
        if self.left_out:
            lines.append(self._left_out_line())
        return "\n".join(["**Your skills.** This list replaces every earlier one.", *lines])

    def render_delta(self, previous: Self) -> str | None:
        """Return what changed, or ``None``. Rows are compared by name."""
        before = {row.name: row for row in previous.skills}
        now = {row.name for row in self.skills}
        new = [row.render() for row in self.skills if row.name not in before]
        changed = [row.render() for row in self.skills if before.get(row.name, row) != row]
        gone = [row.name for row in previous.skills if row.name not in now]

        lines: list[str] = []
        if new:
            lines += ["New:", *new]
        if changed:
            lines += [
                "Changed. If you have opened one, open it again before you use it:",
                *changed,
            ]
        if gone:
            lines.append(
                "No longer in the list. Open one again before you use it, and stop using it if it "
                f"does not open: {', '.join(gone)}"
            )
        if self.left_out != previous.left_out:
            lines.append(self._left_out_line())
        return "\n".join(["**Your skills** have changed.", *lines]) if lines else None

    def _left_out_line(self) -> str:
        return f"Not listed, over the limit: {self.left_out} more."
