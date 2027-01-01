"""``join_metadata_key``: the declared metadata values of a team, joined into one string.

Called directly here, with a setting that is not the workspace's. What the
workspace builds out of it is pinned in
``tests/workspace/test_workspace_path_resolution.py``.
"""

from __future__ import annotations

import pytest
from akgentic.core.utils.serializer import SerializableBaseModel

from akgentic.tool.core.metadata_key import join_metadata_key

_SETTING = "scope_metadata_keys"


class Metadata(SerializableBaseModel):
    """Two business keys, as a real metadata model has."""

    customer_id: str | None = None
    case_id: str | None = None


def test_the_keys_are_joined_in_declaration_order() -> None:
    metadata = Metadata(customer_id="ACME", case_id="42")

    joined = join_metadata_key(["customer_id", "case_id"], metadata, setting=_SETTING)
    reversed_keys = join_metadata_key(["case_id", "customer_id"], metadata, setting=_SETTING)

    assert joined == "customer_id-ACME__case_id-42"
    assert reversed_keys == "case_id-42__customer_id-ACME"


def test_a_repeated_key_counts_once_at_its_first_position() -> None:
    joined = join_metadata_key(
        ["customer_id", "case_id", "customer_id"],
        Metadata(customer_id="ACME", case_id="42"),
        setting=_SETTING,
    )

    assert joined == "customer_id-ACME__case_id-42"


def test_a_separator_inside_a_value_is_encoded() -> None:
    """Neither separator can occur in a value, so no value forges a second key."""
    joined = join_metadata_key(["customer_id"], Metadata(customer_id="a-b_c"), setting=_SETTING)

    assert joined == "customer_id-a%2Db%5Fc"


@pytest.mark.parametrize(
    ("keys", "metadata", "message"),
    [
        pytest.param(
            ["customer"],
            None,
            "scope_metadata_keys ['customer'] were declared, but the team carries no metadata",
            id="no-metadata",
        ),
        pytest.param(
            ["customer"],
            Metadata(customer_id="ACME"),
            "scope_metadata_keys names 'customer', which is not a field of Metadata",
            id="unknown-key",
        ),
        pytest.param(
            ["case_id"],
            Metadata(case_id=""),
            "the team's metadata carries no value for 'case_id'",
            id="missing-value",
        ),
    ],
)
def test_a_refusal_names_the_setting_it_was_given(
    keys: list[str], metadata: Metadata | None, message: str
) -> None:
    with pytest.raises(ValueError) as excinfo:
        join_metadata_key(keys, metadata, setting=_SETTING)

    assert str(excinfo.value) == message
