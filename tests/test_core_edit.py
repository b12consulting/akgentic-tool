"""``substitute_edit`` with ``replace_all``: it always ends (issue #489)."""

from __future__ import annotations

import pytest

from akgentic.tool.core.edit import EditItem, EditMatcher, substitute_edit


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    ("content", "old", "new", "expected"),
    [
        pytest.param("a b a", "a", "aa", "aa b aa", id="new-contains-old"),
        pytest.param("a b a", "a", "a", "a b a", id="new-equals-old"),
        pytest.param("aab", "ab", "b", "ab", id="replacement-makes-a-new-match"),
        pytest.param("a b", "", "x", None, id="empty-old"),
        pytest.param("a b", "c", "x", None, id="not-found"),
        pytest.param(
            "x = 1\ny\nx = 1\n", "x  = 1\n", "x  = 2\n", "x  = 2\ny\nx  = 2\n", id="approx"
        ),
    ],
)
def test_replace_all_ends(content: str, old: str, new: str, expected: str | None) -> None:
    item = EditItem(path="notes.md", old_string=old, new_string=new, replace_all=True)

    assert substitute_edit(EditMatcher(), content, item) == expected
