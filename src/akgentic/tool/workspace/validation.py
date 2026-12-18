"""What a workspace accepts on write: the validator seam and the one it ships.

Every write is shown to an ordered chain of :class:`WriteValidator`. The chain
always starts with :class:`NameAndContentValidator`; a deployment appends its
own (a malware scanner, say) by registering a class in
:data:`WRITE_VALIDATOR_CLASSES` and naming it in ``AKGENTIC_WORKSPACE_VALIDATORS``.

A validator sees a path and the bytes, never the backend, so the same chain
serves any :class:`~akgentic.tool.workspace.workspace.Workspace`.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath
from typing import Protocol

from akgentic.tool.workspace.models import GITIGNORE_NAME, RAGIGNORE_FILE


class WriteRefusedError(PermissionError):
    """A write a validator refused. Its message is written for whoever wrote.

    A ``PermissionError`` so every existing ``except PermissionError`` keeps
    catching it, as it does :class:`~akgentic.tool.workspace.workspace.PathEscapeError`.
    """


class WriteValidator(Protocol):
    """One check a write must pass before any byte reaches the workspace.

    Building one must be cheap and connect to nothing: a workspace builds its
    chain when it is opened, and the server opens one per request.
    """

    def check(self, path: str, data: bytes) -> None:
        """Raise :class:`WriteRefusedError` if *data* may not be stored at *path*."""


EXTENSIONS_ENV = "AKGENTIC_WORKSPACE_EXTENSIONS"
"""Comma-separated extensions that replace :data:`WRITABLE_EXTENSIONS`."""

VALIDATORS_ENV = "AKGENTIC_WORKSPACE_VALIDATORS"
"""Comma-separated :data:`WRITE_VALIDATOR_CLASSES` names, run in that order after the default."""

_ZIP = (b"PK\x03\x04",)
_OLE = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",)
_JPEG = (b"\xff\xd8\xff",)

SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".docx": _ZIP,
    ".xlsx": _ZIP,
    ".pptx": _ZIP,
    ".epub": _ZIP,
    ".xls": _OLE,
    ".msg": _OLE,
    ".jpg": _JPEG,
    ".jpeg": _JPEG,
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".bmp": (b"BM",),
    ".webp": (b"RIFF",),
}
"""The bytes a binary format starts with. Best effort: the four zip-based formats
share one signature, so a zip renamed ``.docx`` passes."""

TEXT_WRITABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".rst", ".log",
        ".py", ".js", ".ts", ".sh", ".sql", ".css", ".html", ".xml",
        ".json", ".jsonl", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".csv", ".tsv",
    }
)  # fmt: skip
"""Text formats accepted by default; their bytes must be UTF-8."""

WRITABLE_EXTENSIONS: frozenset[str] = TEXT_WRITABLE_EXTENSIONS | frozenset(SIGNATURES)
"""The default write allowlist. A security policy with its own list: nothing
here follows from what the readers or the retrieval index handle."""

OWN_NAMES: frozenset[str] = frozenset({GITIGNORE_NAME, RAGIGNORE_FILE})
"""The extensionless files the workspace writes itself. Every other name needs
an accepted extension, so ``Makefile`` and ``LICENSE`` are refused."""


class NameAndContentValidator:
    """Accept a file whose extension is allowed and whose bytes agree with it.

    A binary format must start with its signature and a text format must be
    UTF-8, so renaming ``tool.exe`` to ``tool.pdf`` or ``tool.txt`` is refused.
    An extension that only ``AKGENTIC_WORKSPACE_EXTENSIONS`` adds is checked by
    name alone. This is not a malware scan: a harmful script is valid text.
    """

    def __init__(self) -> None:
        value = os.environ.get(EXTENSIONS_ENV)
        self._allowed = (
            frozenset(f".{e.strip().lstrip('.').lower()}" for e in value.split(",") if e.strip())
            if value
            else WRITABLE_EXTENSIONS
        )

    def check(self, path: str, data: bytes) -> None:
        name = PurePosixPath(path).name
        ext = PurePosixPath(name).suffix.lower()
        own = name in OWN_NAMES
        if not own and ext not in self._allowed:
            raise WriteRefusedError(
                f"'{name}' is not accepted in the workspace: a file name must end with one of "
                f"{', '.join(sorted(self._allowed))}"
            )
        signatures = SIGNATURES.get(ext)
        if signatures is not None:
            if not data.startswith(signatures):
                raise WriteRefusedError(
                    f"'{name}' is not accepted: its content is not a {ext} file"
                )
        elif own or ext in TEXT_WRITABLE_EXTENSIONS:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                raise WriteRefusedError(
                    f"'{name}' is not accepted: a {ext or 'text'} file must be UTF-8 text"
                ) from None


WRITE_VALIDATOR_CLASSES: dict[str, type[WriteValidator]] = {}
"""The registry a deployment assigns its own validators into, shaped like
``LOCK_BACKEND_CLASSES``. Register in every process that opens a workspace."""


def resolve_write_validators() -> list[WriteValidator]:
    """Build the chain: the default, then what ``AKGENTIC_WORKSPACE_VALIDATORS`` names.

    Raises:
        KeyError: If the variable names an unregistered validator. Opening the
            workspace fails rather than writing without a check that was asked for.
    """
    names = (n.strip() for n in os.environ.get(VALIDATORS_ENV, "").split(","))
    return [NameAndContentValidator(), *(WRITE_VALIDATOR_CLASSES[n]() for n in names if n)]
