"""``EditItem`` refuses what it does not declare (Story 67.1, issue #461).

``workspace_multi_edit(edits: list[EditItem])`` is filled in by the LLM. A misspelt
key on one edit used to be dropped silently; it is now refused with a retry.
"""

from __future__ import annotations

import pytest
from akgentic.core.utils.serializer import SerializableBaseModel
from pydantic import TypeAdapter, ValidationError

from akgentic.tool.core.edit import EditItem

_EDIT = {"path": "notes.md", "old_string": "a", "new_string": "b"}


def test_one_undeclared_key_is_refused() -> None:
    EditItem.model_validate(_EDIT)  # the base payload is valid on its own

    with pytest.raises(ValidationError) as excinfo:
        EditItem.model_validate({**_EDIT, "colour": "x"})

    assert [error["type"] for error in excinfo.value.errors()] == ["extra_forbidden"]


def test_a_misspelt_key_in_a_list_of_edits_is_refused() -> None:
    """The shape the tool takes: ``replaceAll`` for ``replace_all`` is not dropped."""
    edits = [_EDIT, {**_EDIT, "replaceAll": True}]

    with pytest.raises(ValidationError) as excinfo:
        TypeAdapter(list[EditItem]).validate_python(edits)

    (error,) = excinfo.value.errors()
    assert error["type"] == "extra_forbidden"
    assert error["loc"] == (1, "replaceAll")


def test_edit_item_round_trips() -> None:
    item = EditItem(path="notes.md", old_string="a", new_string="b", replace_all=True)

    assert EditItem.model_validate(item.model_dump()) == item


def test_edit_item_stays_a_plain_base_model() -> None:
    assert not issubclass(EditItem, SerializableBaseModel)


def test_the_schema_the_model_reads_is_pinned() -> None:
    """The docstring is the description sent to the LLM, so rewording it is a change."""
    assert EditItem.model_json_schema() == {
        "additionalProperties": False,
        "description": "A single find-and-replace operation for workspace_multi_edit.",
        "properties": {
            "path": {"title": "Path", "type": "string"},
            "old_string": {"title": "Old String", "type": "string"},
            "new_string": {"title": "New String", "type": "string"},
            "replace_all": {"default": False, "title": "Replace All", "type": "boolean"},
        },
        "required": ["path", "old_string", "new_string"],
        "title": "EditItem",
        "type": "object",
    }
