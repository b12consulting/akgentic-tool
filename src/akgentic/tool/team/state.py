"""Structured context states for the team domain (ADR-037 §5).

``TeamRosterState`` and ``RoleCatalogState`` carry the roster and the role
catalog — every role the orchestrator holds a card for, each marked with whether
it may be hired — that used to be re-rendered into the system prompt. Per-agent shaping is
baked in at production time: rows never contain ``#``-prefixed tool actors, and
``is_self`` is set by the provider — the renderers take no agent argument.
"""

from typing import Self

from akgentic.core.utils import SerializableBaseModel
from akgentic.tool.core import ContextState


class TeamMemberRow(SerializableBaseModel):
    """One team member as the roster state carries it.

    ``description`` is what the member is for, set at hire and never changed
    afterwards. It defaults to empty, so a roster persisted before the field
    existed still loads, and an undescribed member renders as it always did.
    """

    name: str
    role: str
    is_self: bool
    description: str = ""


class TeamRosterState(ContextState):
    """The team roster at one point in time, diffable member by member."""

    members: list[TeamMemberRow]

    def render_full(self) -> str:
        """The whole roster, one member line each, the caller's marked ``- [you]``.

        A roster nobody described is byte-identical to the historical
        ``team_members`` prompt.
        """
        if not self.members:
            return ""
        lines = [
            _member_line(member) + (" - [you]" if member.is_self else "") for member in self.members
        ]
        return "**Here is the team member list by name (and role):**\n" + "\n".join(lines)

    def render_delta(self, previous: Self) -> str | None:
        """Who joined and who left since ``previous``, keyed on ``(name, role)``.

        A fire-and-rehire of the same name under a different role surfaces
        honestly as left + joined (ADR-037 §6). Unchanged members are never
        re-listed. The description is not part of the key: it never changes
        after a hire, and a member is announced, described, when it joins.
        """
        current_keys = {(member.name, member.role) for member in self.members}
        previous_keys = {(member.name, member.role) for member in previous.members}
        joined = [m for m in self.members if (m.name, m.role) not in previous_keys]
        left = [m for m in previous.members if (m.name, m.role) not in current_keys]
        if not joined and not left:
            return None
        lines = [f"{_member_line(member)} joined the team." for member in joined]
        lines += [f"{_member_line(member)} left the team." for member in left]
        return "\n".join(lines)


def _member_line(member: TeamMemberRow) -> str:
    """One member: name and role, then ``: description`` when it has one.

    Both renderers go through here, so the full roster and its deltas cannot
    drift. An undescribed member gets no ``:`` and no trailing text, which keeps
    the prompt bytes — and the prompt cache — of a team that describes nobody.
    """
    line = f"{member.name} (role: {member.role})"
    return f"{line}: {member.description}" if member.description else line


class RoleRow(SerializableBaseModel):
    """One role as the catalog state carries it, with whether it may be hired.

    ``can_be_hired`` mirrors ``AgentCard.can_be_hired`` in name and in its
    fail-closed default: a row nobody marked hireable renders as not hireable.
    """

    role: str
    description: str
    skills: list[str]
    can_be_hired: bool = False


class RoleCatalogState(ContextState):
    """The team role catalog at one point in time, diffable role by role."""

    roles: list[RoleRow]

    def render_full(self) -> str:
        """The whole catalog as a markdown list, one bullet per role, each marked hireable or not.

        A catalog in which nothing is hireable is a legitimate configuration, so
        it renders in full and closes with a sentence saying so rather than
        being truncated away. That sentence follows a blank line: written straight
        under the last bullet, markdown would fold it into that bullet.
        """
        if not self.roles:
            return ""
        rendered = "**Here is the team role list:**\n" + "\n".join(
            f"- {_role_line(row)}" for row in self.roles
        )
        if not any(row.can_be_hired for row in self.roles):
            rendered += "\n\nNo role in this list can be hired."
        return rendered

    def render_delta(self, previous: Self) -> str | None:
        """Roles added, removed, or re-described since ``previous``, keyed on role name.

        A role present on both sides whose row changed in any field — description,
        skills, or hireability — is re-described, through the same line renderer
        ``render_full`` uses. Unchanged roles are never re-listed.
        """
        previous_by_role = {row.role: row for row in previous.roles}
        current_by_role = {row.role: row for row in self.roles}
        added = [row for row in self.roles if row.role not in previous_by_role]
        removed = [row for row in previous.roles if row.role not in current_by_role]
        redescribed = [
            row
            for row in self.roles
            if row.role in previous_by_role and previous_by_role[row.role] != row
        ]
        if not added and not removed and not redescribed:
            return None
        lines = [f"Role added — {_role_line(row)}." for row in added]
        lines += [f"Role removed — {row.role}." for row in removed]
        lines += [f"Role re-described — {_role_line(row)}." for row in redescribed]
        return "\n".join(lines)


def _role_line(row: RoleRow) -> str:
    """One described role: name, description, skills, and hireability.

    Both renderings go through here. A hireability marker present in
    ``render_full`` alone would be visible on an agent's first turn and gone
    from every turn after it, which is the delivery path that actually runs.
    """
    marker = "[hireable]" if row.can_be_hired else "[not hireable]"
    return f"{row.role}: {row.description} (Skills: {_skills_str(row)}) {marker}"


def _skills_str(row: RoleRow) -> str:
    """Comma-joined skills, or the literal ``none`` when the list is empty."""
    return ", ".join(row.skills) if row.skills else "none"
