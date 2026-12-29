"""One string out of the team's metadata values that a card's setting declares.

The caller owns what the string is used for, and any limit on its length. This
module imports no ``core`` sibling, so any domain package can use it.
"""

from __future__ import annotations

import string

from akgentic.core.utils.serializer import SerializableBaseModel

# The key's two separators, and the safe set that keeps them unforgeable. Every
# character outside the set is percent-encoded, so neither separator can occur
# inside a value.
_META_PAIR_SEP = "-"
_META_JOIN_SEP = "__"
_META_SAFE = frozenset(string.ascii_letters + string.digits + ".")


def _encode_metadata_value(value: str) -> str:
    """Percent-encode everything outside ``[A-Za-z0-9.]`` (ADR-048 Decision 3).

    Hand-rolled, and it has to be. ``urllib.parse.quote`` cannot implement this:
    its always-safe set is hard-coded as ``ascii_letters + digits + "_.-~"`` and
    **no** argument — ``safe=""`` included — forces ``_``, ``-`` or ``~`` to
    encode. Those are exactly the characters the separators are built from, so
    ``quote`` would leave the join forgeable while looking like it solved the
    problem: a ``customer_id`` of ``ACME__case_id-42`` under ``["customer_id"]``
    would yield the same string as ``["customer_id", "case_id"]`` over ``ACME``
    and ``42``, and two key sets would silently share one key.
    """
    return "".join(
        char if char in _META_SAFE else "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))
        for char in value
    )


def join_metadata_pairs(pairs: list[tuple[str, str]]) -> str:
    """Join (key, value) pairs into the string of :func:`join_metadata_key`, unchecked."""
    return _META_JOIN_SEP.join(
        f"{key}{_META_PAIR_SEP}{_encode_metadata_value(value)}" for key, value in pairs
    )


def join_metadata_key(
    keys: list[str], metadata: SerializableBaseModel | None, *, setting: str
) -> str:
    """Join the declared keys into one string: ``<key>-<enc(value)>__<key>-<enc(value)>``.

    **Keys stay in declaration order** (ADR-048 Decision 3). The declaration is a
    *sequence*, not a set: it is an ordered refinement path whose first key is the
    coarsest scope, so ``["customer_id", "case_id"]`` yields
    ``customer_id-ACME__case_id-42``. The same keys in another order are another
    declaration, and yield another string.

    Duplicates are removed keeping the **first** occurrence, so a repeated key
    adds no scope.

    Every failure below is a hard error, never a fallback: a fallback would
    silently give one team's data to another.

    Args:
        keys: The metadata fields the card declared. Non-empty.
        metadata: The team's metadata — plain data, whose type this package
            never learns.
        setting: The name of the card's setting that declares *keys*, for the
            error messages. Required: a default would name one card's setting in
            another card's error.

    Returns:
        The joined key, of any length.

    Raises:
        ValueError: If the team carries no metadata, if a declared key is not a
            field of the model (a typo must not resolve to a key), or if a value
            is ``None`` or empty (``case_id-`` would be shared by every team that
            left it blank).
    """
    # One ordered, deduped list, computed once and used by both the raise below
    # and the join, so that the two cannot drift. ``dict.fromkeys`` keeps the first
    # occurrence, which is what makes the dedupe stable — ``set`` is what must not
    # appear.
    ordered = list(dict.fromkeys(keys))
    if metadata is None:
        raise ValueError(f"{setting} {ordered!r} were declared, but the team carries no metadata")
    declared = type(metadata).model_fields
    pairs: list[tuple[str, str]] = []
    for key in ordered:
        if key not in declared:
            raise ValueError(
                f"{setting} names {key!r}, which is not a field of {type(metadata).__name__}"
            )
        value = getattr(metadata, key)
        if value is None or str(value) == "":
            raise ValueError(f"the team's metadata carries no value for {key!r}")
        pairs.append((key, str(value)))
    return join_metadata_pairs(pairs)
