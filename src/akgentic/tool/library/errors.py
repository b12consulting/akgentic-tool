"""What the library refuses. Every message can be shown to a user as it is."""

from __future__ import annotations

from akgentic.tool.errors import RetriableError


class LibraryError(RetriableError):
    """Base of the refusals. A store that does not answer raises its driver's own error."""


class RecordChangedError(LibraryError):
    """The record changed since the caller read it."""


class RuleRefusedError(LibraryError):
    """The record breaks a rule, which the message names."""


class NameTakenError(RuleRefusedError):
    """Another skill has this owner, these conditions and this name. Raised by the store."""


class NotAllowedError(LibraryError):
    """The caller can read the record but may not do this."""


class RecordNotFoundError(LibraryError):
    """The record does not exist, or the caller may not know that it does."""
