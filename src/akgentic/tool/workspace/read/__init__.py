"""The read capability of :class:`WorkspaceTool` — read, list, glob, grep, view.

**This is what a capability module is**, and the four that follow copy the shape.
It holds one capability whole: its closures, its parameters (``read/params.py``)
and the private helpers only it uses. It may import the package **spine** —
``workspace.py``, ``models.py``, ``readers.py``, ``event.py``, ``errors.py`` —
and ``akgentic.tool.core``. It must import **no other capability**, and nothing
under ``card/`` at all: importing ``card.anything`` executes ``card/__init__.py``,
which pulls in the journal, the exec machinery, the RAG mixin, the vector-store
registry and the actor. The rule is enforced by
``tests/workspace/test_capability_import_closure.py``, which takes the transitive
closure of this package's own imports from here and checks it against an
allow-list — not by convention, and not by this paragraph.

A read runs on the calling agent's own thread against its own
:class:`~akgentic.tool.workspace.workspace.Filesystem` and reports what it saw
to ``#Workspace`` through a fire-and-forget ``tell`` (ADR-036 §1).

A **text** read asks the actor for nothing at all, so it can never queue behind
another agent's write. A **document** read makes exactly one bounded ask — the
extraction-cache lookup — and that is the one new hop ADR-045 §3 accepts, in
exchange for a cache keyed on the source *bytes* rather than on a filename. What
is behind that ask is a dict lookup with no I/O and no notify; the fill that
follows a miss is a ``tell`` and waits on nothing.

:class:`ReadFactories` is a **mixin**: it declares no Pydantic field, and the
two names it consumes off ``self`` are declared under ``if TYPE_CHECKING:`` so
they reach mypy without ever reaching Pydantic's field collection (ADR-045 §1).
"""

from __future__ import annotations

import io
import re as _re
import stat
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import BinaryContent

from akgentic.tool.errors import RetriableError
from akgentic.tool.workspace.lines import split_lines
from akgentic.tool.workspace.models import PERM_ERR_MSG, content_sha, not_utf8_text
from akgentic.tool.workspace.read.params import (
    WorkspaceGlob,
    WorkspaceGrep,
    WorkspaceList,
    WorkspaceRead,
    WorkspaceView,
)
from akgentic.tool.workspace.readers import _MIME_MAP, DocumentReader, MediaContent
from akgentic.tool.workspace.workspace import PathEscapeError

if TYPE_CHECKING:
    from akgentic.tool.workspace.workspace import Filesystem

_PERM_ERR_MSG = PERM_ERR_MSG
# One refusal for a directory handed to a single-file read, shared by
# ``workspace_read`` and ``workspace_view``: it names the tool that does take one.
_IS_A_DIRECTORY_MSG = "'{path}' is a directory; use workspace_list to see its files."
_REF_RE = _re.compile(r'!!"([^"]+)"|!!(\S+)')

# The two refusals a media-ref token can be answered with, both in the family of
# the three strings ``_expand_media_refs`` already emits and both deliberately
# **not** the "no image found" one: an author told "no image found" for a
# traversal reads it as *the file is missing* and rewrites the same path for ever,
# which is the failure :class:`PathEscapeError` exists to prevent on the mutation
# side.
#
# They are two rather than one because they answer different questions, and a
# reader has to be able to tell which rule refused them.  The first is about the
# pattern as written; the second is about where its matches landed, which is the
# only thing that catches a symlink *inside* the tree pointing out of it.
_REF_ESCAPE_MSG = "[Error: pattern escapes the workspace]"
_REF_OUTSIDE_MSG = "[Error: match resolves outside the workspace]"
_PILLOW_FMT: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
}
_PILLOW_WARN_EMITTED: bool = False  # guards the one-time Pillow-absent warning

# ``workspace_grep`` treats a file as binary when a NUL byte appears this early.
_BINARY_SNIFF_BYTES = 8192
# The final line ``workspace_grep`` adds when a further match exists past the cap.
# No total: counting would mean reading the whole tree, which the early stop avoids.
_GREP_TRUNCATED_NOTE = (
    "[... truncated: showing first {n} matches; narrow pattern, path or include ...]"
)


def _pattern_escapes(pattern: str) -> bool:
    """Whether a caller-supplied glob names something outside the tree *by shape*.

    The three closures that take a pattern from an agent — the media refs,
    ``workspace_glob`` and ``workspace_grep``'s ``include`` — ask this before
    expanding it, and filter every match through
    :meth:`~akgentic.tool.workspace.workspace.Filesystem.contains` afterwards.

    **Why this is not a method on ``Filesystem``.** A *path* rule and a
    *glob-pattern* rule are different questions: the backend answers "does this
    resolve inside the tree", and a pattern has no single resolution until it is
    expanded. The containment answer stays on ``Filesystem``, where every match
    goes through it; the shape check lives here, beside the closures that need it.

    **Why the absolute case is decided here rather than caught.**
    ``Path.glob("/etc/*")`` raises ``NotImplementedError`` on CPython 3.12 and
    ``ValueError`` on 3.13, and ``Path.rglob`` does the same out of
    ``workspace_grep``. A refusal implemented as an ``except`` silently stops
    guarding on an interpreter upgrade, and until then it escapes the COMMAND
    channel uncaught.

    Args:
        pattern: A glob as an agent wrote it, already brace-expanded and
            normalised where the caller does either.

    Returns:
        True when the pattern is absolute or carries a ``..`` component.
    """
    # ``anchor``, not ``is_absolute()``: on Windows ``/etc`` and ``C:x`` are not absolute,
    # and ``Path.glob`` refuses them all the same.
    candidate = Path(pattern)
    return bool(candidate.anchor) or ".." in candidate.parts


def _maybe_resize(data: bytes, suffix: str, max_dim: int, root: Path, path: str) -> bytes:
    """Resize *data* if longest side exceeds *max_dim*, with sidecar cache.

    When *max_dim* is 0, returns *data* unchanged and writes no sidecar.
    When Pillow is not installed, logs a one-time warning and returns *data* unchanged.

    Sidecar naming: ``.{stem}.{ext}.{max_dim}.{ext}`` colocated with the source file.
    """
    if max_dim == 0:
        return data

    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        global _PILLOW_WARN_EMITTED  # noqa: PLW0603
        if not _PILLOW_WARN_EMITTED:
            import logging  # noqa: PLC0415

            logging.getLogger(__name__).warning(
                "Pillow not installed — sending raw image without resizing. "
                'Install with: pip install "akgentic-tool[vision]"'
            )
            _PILLOW_WARN_EMITTED = True
        return data

    p = Path(path)
    sidecar_name = f".{p.stem}{p.suffix}.{max_dim}{p.suffix}"
    sidecar_path = root / p.parent / sidecar_name

    if sidecar_path.exists():
        return sidecar_path.read_bytes()

    img = Image.open(io.BytesIO(data))
    if max(img.size) <= max_dim:
        return data  # already within limit — no resize, no sidecar

    img.thumbnail((max_dim, max_dim), Image.LANCZOS)  # type: ignore[attr-defined]
    buf = io.BytesIO()
    fmt = _PILLOW_FMT.get(suffix, "JPEG")
    img.save(buf, format=fmt)
    resized = buf.getvalue()
    sidecar_path.write_bytes(resized)
    return resized


def _paginate(raw: str, offset: int, limit: int) -> tuple[str, bool]:
    """Number *raw*'s lines within the requested window.

    Lines are the spine's — :func:`~akgentic.tool.workspace.lines.split_lines`,
    breaking on ``\\r\\n``, ``\\r`` and ``\\n`` — rather than
    :meth:`str.splitlines`, which starts a line at eight further characters the
    retrieval splitter does not. A body carrying one of those, and an extracted
    deck carries several, was numbered one way here and another way there, so the
    gutter an agent read and the line a chunk was minted against named different
    regions of one file.

    Returns:
        The numbered text — with a truncation notice when the window stops short
        — and whether the window covered the **whole** file. The flag is derived
        from the same clamped bounds the text is, so what a read records about
        itself can never disagree with what the agent was shown.
    """
    lines = split_lines(raw)
    total = len(lines)
    start = max(0, offset - 1)
    end = min(start + limit, total)
    numbered = "\n".join(f"{start + i + 1:<6}{line}" for i, line in enumerate(lines[start:end]))
    if end < total:
        numbered += f"\n[... truncated: {total} lines total, showing {start + 1}-{end} ...]"
    return numbered, start == 0 and end == total


def _grep_candidates(backend: Filesystem, search_root: Path, include_glob: str) -> list[Path]:
    """The files ``workspace_grep`` reads, in the order it reads them.

    Every regular file under *search_root* matching *include_glob*, cheapest
    check first, and **nothing is read here**:

    1. A ``.git`` component anywhere in the workspace-relative path skips it —
       a string test, no I/O. So ``path=".git"`` searches nothing.
    2. :meth:`~akgentic.tool.workspace.workspace.Filesystem.contains` drops a
       candidate that resolves outside the tree, so an escaping symlink never
       reaches the read and never spends the match budget.
    3. One ``stat`` — following symlinks, so an in-tree link is keyed by its
       in-tree target — answers both "regular file" and the mtime. A candidate
       that vanished since the walk raises ``OSError`` and is skipped, and so
       is a symlink loop, which one bad link must not turn into a failed call.

    ``Path.rglob`` does not descend into a symlinked directory, so a link to an
    ancestor neither loops nor duplicates.

    Returns:
        The candidates, newest ``st_mtime`` first, ties broken by
        workspace-relative POSIX path ascending.
    """
    keyed: list[tuple[float, str, Path]] = []
    for candidate in search_root.rglob(include_glob or "*"):
        rel = candidate.relative_to(backend.root)
        if ".git" in rel.parts:
            continue
        try:
            if not backend.contains(candidate):
                continue
            st = candidate.stat()
        except (OSError, RuntimeError):  # RuntimeError: a symlink loop, on 3.12's resolve()
            continue
        if stat.S_ISREG(st.st_mode):
            keyed.append((-st.st_mtime, rel.as_posix(), candidate))
    keyed.sort(key=lambda entry: (entry[0], entry[1]))
    return [candidate for _, _, candidate in keyed]


def _grep_python(
    backend: Filesystem,
    search_root: Path,
    pattern: str,
    include_glob: str,
    max_results: int,
    max_line_len: int,
) -> tuple[list[tuple[Path, int, str]], bool]:
    """Search file contents with Python ``re`` — ``workspace_grep``'s only engine.

    The pattern is compiled before any walk, so an invalid one is refused
    without touching the tree. Files come from :func:`_grep_candidates`; one
    whose read raises ``OSError`` is skipped, and so is one with a NUL byte in
    its first :data:`_BINARY_SNIFF_BYTES` bytes. Text is decoded lossily
    (``errors="replace"``), so a non-UTF-8 match line comes back rather than
    raising. Lines are the spine's
    (:func:`~akgentic.tool.workspace.lines.split_lines`), so a line number here
    is the line ``workspace_read`` shows.

    Args:
        backend: The workspace; its root anchors the ``.git`` test and the order.
        search_root: Resolved directory to search under.
        pattern: Python regex pattern.
        include_glob: Glob to restrict which files are searched (empty = all).
        max_results: Total number of matching lines to return, across all files.
        max_line_len: Cut every returned line to this many characters.

    Returns:
        ``(file_path, line_number, line_text)`` tuples, and whether a further
        match exists past *max_results*. The search stops at that match.

    Raises:
        re.error: If *pattern* is not a valid regex.
    """
    compiled = _re.compile(pattern)
    results: list[tuple[Path, int, str]] = []
    for fpath in _grep_candidates(backend, search_root, include_glob):
        try:
            data = fpath.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:_BINARY_SNIFF_BYTES]:
            continue
        text = data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(split_lines(text), start=1):
            if compiled.search(line):
                if len(results) >= max_results:
                    return results, True
                results.append((fpath, lineno, line[:max_line_len]))
    return results, False


def _extract_document(
    backend: Filesystem,
    document_reader: DocumentReader,
    lookup: Callable[[str, str], str | None],
    remember: Callable[[str, str, str], None],
    path: str,
    force_regeneration: bool,
) -> str:
    """Return the Markdown extraction of the document at *path*, through the cache.

    The cache is keyed on the source **bytes**, so the source is read on a hit
    as well. That read is milliseconds against an extraction measured in
    seconds, and it is what makes a replaced file read as the replacement.

    Args:
        backend: The workspace to read the source bytes from.
        document_reader: The configured extractor.
        lookup: The card's cache lookup, ``(path, source_sha) -> markdown | None``.
        remember: The card's cache fill, ``(path, source_sha, markdown)``.
        path: Workspace-relative path of the document.
        force_regeneration: Bypass a valid cached extraction and re-extract.

    Returns:
        The extracted Markdown, from the cache or freshly produced.
    """
    content_bytes = backend.read(path)
    source_sha = content_sha(content_bytes)
    cached = None if force_regeneration else lookup(path, source_sha)
    if cached is not None:
        return cached
    raw = document_reader.extract_text(content_bytes, path)
    remember(path, source_sha, raw)
    return raw


_BRACE_RE = _re.compile(r"\{([^{}]+)\}")


def _normalize_glob_pattern(pattern: str) -> str:
    """Ensure '**' only appears as a standalone path component.

    Fixes patterns like '**.py' → '**/*.py' that are rejected by Python 3.12
    pathlib.glob() with: ValueError: '**' can only be an entire path component.
    """
    parts = pattern.split("/")
    result: list[str] = []
    for part in parts:
        if "**" in part and part != "**":
            result.append("**")
            remainder = part.replace("**", "*")
            if remainder not in ("", "*"):
                result.append(remainder)
        else:
            result.append(part)
    return "/".join(result)


def _expand_braces(pattern: str) -> list[str]:
    """Expand brace groups in a glob pattern into multiple patterns.

    Handles multiple non-nested brace groups via recursion.
    Patterns without braces are returned as-is (passthrough).

    Args:
        pattern: Glob pattern, potentially containing brace groups like ``{py,js}``.

    Returns:
        List of fully expanded patterns (one entry if no braces found).
    """
    match = _BRACE_RE.search(pattern)
    if not match:
        return [pattern]
    prefix = pattern[: match.start()]
    suffix = pattern[match.end() :]
    alternatives = match.group(1).split(",")
    expanded: list[str] = []
    for alt in alternatives:
        expanded.extend(_expand_braces(f"{prefix}{alt.strip()}{suffix}"))
    return expanded


def _capped_text(text: str, limit: int) -> tuple[str, bool]:
    """*text* cut to its first *limit* lines, saying so when it was cut.

    Lines are the spine's (:func:`~akgentic.tool.workspace.lines.split_lines`),
    the same lines ``workspace_read`` numbers.

    Returns:
        The text to show, and whether it is the **whole** file. As with
        :func:`_paginate`, the flag comes from the same comparison that decides
        the cut, so what the command records can never disagree with what it
        showed.
    """
    lines = split_lines(text)
    if len(lines) <= limit:
        return text, True
    shown = "\n".join(lines[:limit])
    return f"{shown}\n… ({len(lines)} lines; showing 1–{limit})", False


def _render_listing(backend: Filesystem, path: str, depth: int) -> str:
    """Render *path* flat or as a tree — the one rendering ``workspace_list`` and its command share.

    Raises:
        RetriableError: If the directory does not exist, *path* is a file, or it
            escapes the workspace root.
    """
    try:
        resolved = backend.resolve_path(path) if path else backend.root

        entries = backend.list(path)
        if not entries:
            return "Empty directory."

        if depth == 1:
            # Flat list — no tree connectors
            lines: list[str] = []
            for entry in entries:
                if entry.is_dir:
                    lines.append(f"{entry.name}/")
                else:
                    lines.append(f"{entry.name} ({entry.size} bytes)")
            return "\n".join(lines)
        # ASCII tree — depth=0 means unlimited, depth>1 means N levels
        tree_lines = _build_tree(resolved, max_depth=depth)
        return ".\n" + "\n".join(tree_lines) if tree_lines else "Empty directory."
    except (FileNotFoundError, NotADirectoryError):
        raise RetriableError(f"Directory not found: {path}")
    except PermissionError:
        raise RetriableError(_PERM_ERR_MSG)


def _render_glob(backend: Filesystem, pattern: str, path: str, max_results: int) -> str:
    """Render what *pattern* matches — the one rendering ``workspace_glob`` and its command share.

    Raises:
        RetriableError: If *path* or *pattern* escapes the workspace root.
    """
    try:
        search_root = backend.resolve_path(path) if path else backend.root
        seen: set[Path] = set()
        raw_matches: list[Path] = []
        for expanded_pattern in _expand_braces(pattern):
            safe_pattern = _normalize_glob_pattern(expanded_pattern)
            # After both rewrites, never before: ``{..,src}/*`` is a legal
            # shape until ``_expand_braces`` has turned it into ``../*``.
            if _pattern_escapes(safe_pattern):
                raise PathEscapeError(f"Pattern '{safe_pattern}' escapes workspace root")
            for m in search_root.glob(safe_pattern, case_sensitive=False):
                if m.is_file() and m not in seen and backend.contains(m):
                    seen.add(m)
                    raw_matches.append(m)
        all_matches = sorted(
            raw_matches,
            key=lambda match: match.stat().st_mtime,
            reverse=True,
        )
        truncated = len(all_matches) > max_results
        shown = [m.relative_to(backend.root).as_posix() for m in all_matches[:max_results]]
        if not shown:
            return "No files found."
        result = "\n".join(shown)
        if truncated:
            result += (
                f"\n[... truncated: {len(all_matches)} total, showing first {max_results} ...]"
            )
        return result
    except PermissionError:
        raise RetriableError(_PERM_ERR_MSG)


def _render_grep(
    backend: Filesystem,
    pattern: str,
    path: str,
    include: str,
    max_results: int,
    max_line_len: int,
) -> str:
    """Render the lines *pattern* hits — the one rendering ``workspace_grep`` and its command share.

    One ``path:lineno: line`` per match, at most *max_results* of them, then
    :data:`_GREP_TRUNCATED_NOTE` as a final line when a further match exists.

    Raises:
        RetriableError: If *pattern* is not a valid regex, or *path* or *include*
            escapes the workspace root.
    """
    try:
        search_root = backend.resolve_path(path) if path else backend.root
        # ``include`` reaches ``Path.rglob`` and then a read of every candidate,
        # so an unvalidated one leaks file *contents* rather than names. The
        # shape check refuses an absolute or ``..`` include before any walk;
        # ``backend.contains`` then filters each candidate the walk yields.
        if include and _pattern_escapes(include):
            raise PathEscapeError(f"Pattern '{include}' escapes workspace root")

        matches, truncated = _grep_python(
            backend, search_root, pattern, include, max_results, max_line_len
        )
        if not matches and not truncated:
            return "No matches found."

        result_lines = [
            f"{fpath.relative_to(backend.root).as_posix()}:{lineno}: {line}"
            for fpath, lineno, line in matches
        ]
        if truncated:
            result_lines.append(_GREP_TRUNCATED_NOTE.format(n=max_results))
        return "\n".join(result_lines)
    except PermissionError:
        raise RetriableError(_PERM_ERR_MSG)
    except _re.error as e:
        raise RetriableError(f"Invalid regex pattern: {e}")


def _build_tree(
    root: Path,
    prefix: str = "",
    current_depth: int = 0,
    max_depth: int = 0,
) -> list[str]:
    """Render directory entries as an ASCII tree recursively.

    Args:
        root: Filesystem path of the directory to render.
        prefix: Current indentation prefix string for rendering.
        current_depth: Current recursion depth (0 = top level).
        max_depth: Max depth to recurse (0 = unlimited, N = stop at N).

    Returns:
        List of rendered lines (one per entry, no trailing newline).
    """
    try:
        children = list(root.iterdir())
    except PermissionError:
        return []

    dirs = sorted([c for c in children if c.is_dir()], key=lambda c: c.name)
    files = sorted([c for c in children if c.is_file()], key=lambda c: c.name)
    entries = dirs + files

    lines: list[str] = []
    for i, entry in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "
        if entry.is_dir():
            lines.append(f"{prefix}{connector}{entry.name}/")
            # Recurse if max_depth is unlimited (0) or we haven't reached the limit
            if max_depth == 0 or current_depth + 1 < max_depth:
                extension = "    " if is_last else "│   "
                lines.extend(_build_tree(entry, prefix + extension, current_depth + 1, max_depth))
        else:
            size = entry.stat().st_size
            lines.append(f"{prefix}{connector}{entry.name} ({size} bytes)")

    return lines


class ReadFactories:
    """The read-side factory bodies of :class:`WorkspaceTool`.

    Declares **no Pydantic field**: the annotations below are inside
    ``if TYPE_CHECKING:``, so they are never executed and never reach
    ``__annotations__``, which is where Pydantic v2 collects fields from across
    the MRO. mypy reads them normally.

    ``workspace`` is declared as a read-only *property* rather than a plain
    attribute because that is what the card provides, and mypy refuses to
    override a writeable attribute with a property.
    """

    if TYPE_CHECKING:

        @property
        def workspace(self) -> Filesystem: ...

        def _observation_recorder(self) -> Callable[[str, bytes, bool], None]: ...

        def _extract_lookup(self) -> Callable[[str, str], str | None]: ...

        def _extract_recorder(self) -> Callable[[str, str, str], None]: ...

    def _expand_media_refs(self, prompt: str) -> list[str | MediaContent]:
        """Expand ``!!glob_pattern`` tokens in a prompt into binary image content.

        Supports both ``!!pattern`` (no spaces) and ``!!"pattern with spaces"`` (quoted).

        For each ``!!pattern`` or ``!!"pattern"`` token:
        - Image matches (extension in ``_MIME_MAP``) → ``MediaContent`` objects (sorted by path)
        - Document-only matches (extension in ``DocumentReader.extensions`` but NOT in
          ``_MIME_MAP``) → ``"!!name[=> Use workspace_read tool]"`` hint strings
        - No matches at all → ``"!!_pattern_[Error: no image found]"``
        - A pattern that names anything outside the tree → the refusal string, and
          nothing else (see :meth:`_expand_one_media_ref`)

        Pure-text prompts (no ``!!`` tokens) return ``[prompt]``.

        .. note::
            The returned list may contain trailing empty strings (``""``) when the
            prompt ends with a ``!!token`` with no text following it.  Consumers
            that only care about non-empty parts should filter out empty strings::

                parts = [p for p in result if p != ""]

        Args:
            prompt: Input prompt string potentially containing ``!!glob_pattern`` tokens.

        Returns:
            Mixed list of plain strings and ``MediaContent`` objects.  May include
            trailing ``""`` entries when the last character of *prompt* is part of
            an expanded token.

        Raises:
            RuntimeError: If :meth:`observer` has not been called yet (workspace
                not initialised).
        """
        parts: list[str | MediaContent] = []
        last = 0
        for m in _REF_RE.finditer(prompt):
            if m.start() > last:
                parts.append(prompt[last : m.start()])
            parts.extend(self._expand_one_media_ref(m.group(1) or m.group(2)))
            last = m.end()
        parts.append(prompt[last:])
        return parts

    def _expand_one_media_ref(self, pattern: str) -> list[str | MediaContent]:
        """What one ``!!`` token expands to — the containment rule's media-ref site.

        The pattern arrives **verbatim from the agent's prompt**, so it is a
        pattern and not a licence: it is refused when it is absolute, when it
        carries a ``..`` component (:func:`_pattern_escapes`), or when any match
        resolves outside the tree.

        The third clause is the defence-in-depth one, and it is not redundant: a
        symlink *inside* the tree pointing out of it satisfies both shape rules
        and still escapes. It answers with its **own** refusal, because the two
        rules refuse different things and a reader has to be able to tell which
        one caught them — and because one message for both would let the shape
        check be deleted with no spec going red, since every traversal that
        matches anything would still be refused by the match test.

        A token with any escaping match is refused **whole**, which is what every
        other capability already does with such a path: ``Filesystem.read`` of
        that symlink raises too.

        A refusal emits the refusal string and nothing else. In particular the
        document-hint branch is not reached, because ``!!name[=> Use
        workspace_read tool]`` discloses a filename, and the journal sibling's
        filenames were exactly what the audit's ``.git`` probe recovered.

        Args:
            pattern: One token's glob, as written.

        Returns:
            The parts this token contributes, in order.
        """
        if _pattern_escapes(pattern):
            return [f"!!{pattern}{_REF_ESCAPE_MSG}"]
        backend = self.workspace
        all_matches = sorted(p for p in backend.root.glob(pattern) if p.is_file())
        if any(not backend.contains(p) for p in all_matches):
            return [f"!!{pattern}{_REF_OUTSIDE_MSG}"]
        image_matches = [p for p in all_matches if p.suffix.lower() in _MIME_MAP]
        doc_matches = [
            p
            for p in all_matches
            if p.suffix.lower() in DocumentReader.extensions and p.suffix.lower() not in _MIME_MAP
        ]
        if not image_matches and not doc_matches:
            return [f"!!{pattern}[Error: no image found in the workspace]"]
        if not image_matches:
            return [f"!!{path.name}[=> Use workspace_read tool]" for path in doc_matches]
        parts: list[str | MediaContent] = []
        for path in image_matches:
            try:
                data = path.read_bytes()
            except OSError:
                parts.append(f"!!{path.name}[Error: file unreadable]")
                continue
            parts.append(MediaContent(data=data, media_type=_MIME_MAP[path.suffix.lower()]))
        return parts

    def _read_factory(self, params: WorkspaceRead) -> Callable[..., Any]:
        """Create the ``workspace_read`` tool callable.

        Args:
            params: Read capability configuration.

        Returns:
            Callable that reads a workspace file with pagination.
        """
        backend = self.workspace
        record = self._observation_recorder()
        lookup = self._extract_lookup()
        remember = self._extract_recorder()
        _dr_cfg = params.document_reader
        document_reader: DocumentReader | None = (
            DocumentReader() if _dr_cfg is True else _dr_cfg or None
        )

        def workspace_read(
            path: str,
            offset: int = 1,
            limit: int = params.default_limit,
            force_document_regeneration: bool = params.force_document_regeneration,
        ) -> str:
            """Read a file from the team workspace.

            Args:
                path: Relative path from workspace root (e.g. "src/main.py").
                offset: First line to return, 1-indexed. Defaults to 1.
                limit: Maximum lines to return. Defaults to 2000.
                force_document_regeneration: If True, ignore a valid cached
                    extraction and re-extract the document, replacing the cached
                    entry with the result. Defaults to False.

            Returns:
                File contents with 1-indexed line numbers prefixed.
                Truncated files include a trailing notice.

            Raises:
                RetriableError: If the path does not exist, is a directory,
                    escapes the workspace root, or is not UTF-8 text.
                ValueError: If the file is a binary format and
                    ``document_reader`` is not configured.
            """
            ext = Path(path).suffix.lower()

            # ValueError check outside try -- configuration error, not retryable
            if document_reader is None and ext in DocumentReader.extensions:
                raise ValueError(
                    "Binary file reading requires document_reader. "
                    'Install: pip install "akgentic-tool[docs]"'
                )

            try:
                # Raw source bytes, and only on the branch that actually read them.
                # A document read shows extracted Markdown rather than the file, so
                # a digest of bytes the agent never saw would be a false observation
                # — the cache's own digest below is a different thing entirely.
                observed: bytes | None = None
                if document_reader is not None and ext in document_reader.extensions:
                    raw = _extract_document(
                        backend,
                        document_reader,
                        lookup,
                        remember,
                        path,
                        force_document_regeneration,
                    )
                else:
                    # Text path (existing logic)
                    observed = backend.read(path)
                    raw = observed.decode("utf-8")

                numbered, full = _paginate(raw, offset, limit)
                if observed is not None:
                    # One recording call per invocation, whatever the file's size.
                    record(path, observed, full)
                return numbered
            except (FileNotFoundError, NotADirectoryError):
                # ``notes.md/x``: a file used as a directory is a path that does not exist.
                raise RetriableError(f"File not found: {path}")
            except IsADirectoryError:
                raise RetriableError(_IS_A_DIRECTORY_MSG.format(path=path))
            except PermissionError:
                raise RetriableError(_PERM_ERR_MSG)
            except UnicodeDecodeError as exc:
                # A refusal, not a crash: nothing was recorded, so the write gate
                # still treats the file as unread and the agent decides what next.
                raise RetriableError(not_utf8_text(path, exc)) from exc

        workspace_read.__doc__ = params.format_docstring(workspace_read.__doc__)
        return workspace_read

    def _list_factory(self, params: WorkspaceList) -> Callable[..., Any]:
        """Create the ``workspace_list`` tool callable.

        Args:
            params: List capability configuration.

        Returns:
            Callable that lists workspace directory contents (flat or tree).
        """
        backend = self.workspace

        def workspace_list(path: str = "", depth: int = params.max_depth) -> str:
            """List the contents of a directory in the team workspace.

            Args:
                path: Relative directory path. Defaults to workspace root.
                depth: Tree depth. 1 = flat list (default), 0 = unlimited tree,
                    N > 1 = tree N levels deep.

            Returns:
                Flat list or ASCII tree of entries. Directories shown as ``name/``,
                files as ``name (N bytes)``. Returns "Empty directory." if no entries.

            Raises:
                RetriableError: If the directory does not exist, the path points at
                    a file rather than a directory, or the path escapes the
                    workspace root.
            """
            return _render_listing(backend, path, depth)

        workspace_list.__doc__ = params.format_docstring(workspace_list.__doc__)
        return workspace_list

    def _read_command_factory(self, params: WorkspaceRead) -> Callable[..., Any]:
        """Create the ``/workspace_read`` command — the human's look at a text file.

        **It records what it showed as this agent's observation** — full when the
        whole file fit under ``default_limit``, partial when it was cut, exactly as
        the tool's own read does. That rests on an assumption: the command arrives
        through ``BaseAgent._dispatch_command`` (akgentic-agent), which appends the
        result to the agent's LLM context, so the agent has seen these bytes. A
        caller that runs it any other way — ``CommandRegistry.callable(name)``
        from code, or an adapter that does not write the result into the agent's
        context — would leave the agent holding an observation of text it never
        saw, and the write gate would then admit a blind overwrite of the file.
        Such a caller must not record. See the *ASSUMPTION* block on the write
        gate's human mode (``write/gate.py``), which carries the same contract.

        It never invokes the document reader: a human command must not spend LLM
        credits, and a document read shows derived Markdown, which would be a
        false observation of the source bytes anyway.

        Args:
            params: Read capability configuration; ``default_limit`` caps the lines.

        Returns:
            Callable named ``workspace_read`` that returns the file's text.
        """
        backend = self.workspace
        limit = params.default_limit
        record = self._observation_recorder()

        def workspace_read(filepath: str) -> str:
            """Show a text file from the team workspace.

            Long files are cut at the configured line limit, with a note saying how
            many lines there are.

            Example: /workspace_read docs/notes.md
            """
            try:
                observed = backend.read(filepath)
                text = observed.decode("utf-8")
            except (FileNotFoundError, NotADirectoryError):
                return f"File not found: {filepath}"
            except IsADirectoryError:
                return f"Is a directory: {filepath} — use /workspace_list"
            except PermissionError:
                return _PERM_ERR_MSG
            except UnicodeDecodeError:
                return f"Not a text file: {filepath}"
            # Recorded only on the text path, never on a refusal — see the factory
            # docstring for why recording here at all depends on how it was called.
            shown, full = _capped_text(text, limit)
            record(filepath, observed, full)
            return shown

        return workspace_read

    def _list_command_factory(self, params: WorkspaceList) -> Callable[..., Any]:
        """Create the ``/workspace_list`` command — the tool's rendering, for the human.

        Args:
            params: List capability configuration; ``max_depth`` is the default depth.

        Returns:
            Callable named ``workspace_list`` that renders a directory.
        """
        backend = self.workspace

        def workspace_list(path: str = "", depth: int = params.max_depth) -> str:
            """List a directory of the team workspace — flat, or as a tree DEPTH levels deep.

            Depth 1 is a flat list and 0 is the whole tree.

            Example: /workspace_list docs 2
            """
            try:
                return _render_listing(backend, path, depth)
            except RetriableError as refusal:
                return str(refusal)

        return workspace_list

    def _glob_factory(self, params: WorkspaceGlob) -> Callable[..., Any]:
        """Create the ``workspace_glob`` tool callable.

        Args:
            params: Glob capability configuration.

        Returns:
            Callable that searches the workspace via glob patterns.
        """
        backend = self.workspace
        max_results = params.max_results

        def workspace_glob(pattern: str, path: str = "") -> str:
            """Find files matching a glob pattern in the team workspace.

            Args:
                pattern: Glob pattern (e.g. "**/*.py", "src/**/*.ts").
                path: Subdirectory to search within. Defaults to workspace root.

            Returns:
                Newline-separated list of relative file paths, or "No files found."
                Includes truncation notice if more than max_results files matched.

            Raises:
                RetriableError: If the path or the pattern escapes the workspace root.
            """
            return _render_glob(backend, pattern, path, max_results)

        workspace_glob.__doc__ = params.format_docstring(workspace_glob.__doc__)
        return workspace_glob

    def _glob_command_factory(self, params: WorkspaceGlob) -> Callable[..., Any]:
        """Create the ``/workspace_glob`` command — the tool's rendering, for the human.

        Args:
            params: Glob capability configuration; ``max_results`` caps the list.

        Returns:
            Callable named ``workspace_glob`` that lists the matching files.
        """
        backend = self.workspace
        max_results = params.max_results

        def workspace_glob(pattern: str, path: str = "") -> str:
            """Find files of the team workspace by glob pattern, newest first.

            Give a directory after the pattern to search only under it.

            Example: /workspace_glob '**/*.md' docs
            """
            try:
                return _render_glob(backend, pattern, path, max_results)
            except RetriableError as refusal:
                return str(refusal)

        return workspace_glob

    def _grep_factory(self, params: WorkspaceGrep) -> Callable[..., Any]:
        """Create the ``workspace_grep`` tool callable.

        Args:
            params: Grep capability configuration.

        Returns:
            Callable that searches workspace file contents by regex.
        """
        backend = self.workspace
        max_results = params.max_results
        max_line_len = params.max_line_length

        def workspace_grep(pattern: str, path: str = "", include: str = "") -> str:
            """Search file contents using a regex pattern in the team workspace.

            Searches every regular file under path that matches include,
            skipping any .git directory and binary files (a NUL byte in the
            first 8 KiB). .gitignore is not honoured. Newest-modified files come
            first, ties by path; lines within a file are in file order. At most
            a configured number of matching lines are returned in total, each
            cut to a configured length. When results are cut, a final
            "[... truncated: ...]" line says so: narrow the pattern, path or
            include to see the rest.

            Args:
                pattern: Regular expression pattern (Python re syntax).
                path: Subdirectory to search within. Defaults to workspace root.
                include: Glob pattern to restrict which files are searched
                    (e.g. "*.py", "*.ts"). Empty = all files.

            Returns:
                One "path:lineno: line" per matching line, or "No matches found."

            Raises:
                RetriableError: If pattern is not a valid regex, or the path or the
                    include glob escapes the workspace root.
            """
            return _render_grep(backend, pattern, path, include, max_results, max_line_len)

        workspace_grep.__doc__ = params.format_docstring(workspace_grep.__doc__)
        return workspace_grep

    def _grep_command_factory(self, params: WorkspaceGrep) -> Callable[..., Any]:
        """Create the ``/workspace_grep`` command — the tool's rendering, for the human.

        Args:
            params: Grep capability configuration; the same result and line caps.

        Returns:
            Callable named ``workspace_grep`` that lists the matching lines.
        """
        backend = self.workspace
        max_results = params.max_results
        max_line_len = params.max_line_length

        def workspace_grep(pattern: str, path: str = "", include: str = "") -> str:
            """Search the team workspace's files by regex — under PATH, in files matching INCLUDE.

            Quote the regex in single quotes: the command line is split like a
            shell's, so outside single quotes a backslash is an escape and is
            dropped — an unquoted \\d arrives as d.

            Example: /workspace_grep 'def \\w+_factory' src
            """
            try:
                return _render_grep(backend, pattern, path, include, max_results, max_line_len)
            except RetriableError as refusal:
                return str(refusal)

        return workspace_grep

    def _view_factory(self, params: WorkspaceView) -> Callable[..., Any]:
        """Create the ``workspace_view`` tool callable.

        Args:
            params: View capability configuration.

        Returns:
            Callable that reads an image from the workspace as BinaryContent.
        """
        backend = self.workspace
        max_dim = params.max_dimension

        def workspace_view(path: str) -> BinaryContent:
            """View an image file from the workspace. Returns the image for vision analysis.

            Use this when you need to visually inspect an image (screenshot, diagram, photo).
            For text extraction from documents (PDF, DOCX), use workspace_read instead.

            Supported formats: PNG, JPEG, GIF, WebP, BMP.

            Args:
                path: Relative path to the image file within the workspace.

            Returns:
                BinaryContent with the image bytes and MIME type.

            Raises:
                RetriableError: If the path does not exist, is a directory, escapes the
                    workspace root, or the file extension is not a supported image format.
            """
            try:
                data = backend.read_bytes(path)
            except (FileNotFoundError, NotADirectoryError):
                raise RetriableError(f"File not found: {path}")
            except IsADirectoryError:
                raise RetriableError(_IS_A_DIRECTORY_MSG.format(path=path))
            except PermissionError:
                raise RetriableError(_PERM_ERR_MSG)
            try:
                suffix = PurePosixPath(path).suffix.lower()
                mime = _MIME_MAP.get(suffix)
                if mime is None:
                    raise RetriableError(
                        f"Unsupported image format '{suffix}'. "
                        f"Supported: {', '.join(sorted(_MIME_MAP))}. "
                        f"For documents, use workspace_read instead."
                    )
                data = _maybe_resize(data, suffix, max_dim, backend.root, path)
                return BinaryContent(data=data, media_type=mime)
            except RetriableError:
                raise

        workspace_view.__doc__ = params.format_docstring(workspace_view.__doc__)
        return workspace_view
