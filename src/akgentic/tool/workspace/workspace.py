"""Workspace Protocol, Filesystem implementation, and get_workspace() factory.

Provides a secure, team-scoped filesystem backend for workspace tools.
All path operations validate that the resolved path stays within the workspace root
to prevent directory traversal attacks.

The workspace root is derived from the ``AKGENTIC_WORKSPACES_ROOT`` environment
variable (default: ``./workspaces``).  :func:`meta_dir_for` derives the metadata
directory that sits **beside** each tree from that same root and from nothing
else, so two processes that reach one tree reach one metadata directory by
construction rather than by two variables agreeing.

:func:`resolve_workspace_path` also lives here — the **one** place a workspace
directory is derived (ADR-048 Decision 5). It sits beside :func:`get_workspace`
because that is the only other function that turns a name into a tree.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import shutil
import string
import time
from pathlib import Path, PurePosixPath
from typing import Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel

from akgentic.core.utils.serializer import SerializableBaseModel
from akgentic.tool.core.locks import retry_while_open
from akgentic.tool.workspace.models import (
    GIT_DIR_SUFFIX,
    META_DIR_SUFFIX,
    STAGING_SWEEP_GRACE_S,
)

logger = logging.getLogger(__name__)

# Creation mode for a newly written file, before the process umask is applied by
# the kernel.  Matching what a plain ``open(path, "wb")`` would request keeps the
# staged file's mode identical to an unstaged write's — see Filesystem.write.
_DEFAULT_FILE_MODE = 0o666

# Budget in bytes for the target's own name inside a staging file's name.  The
# affixes around it cost 38 bytes (two dots, 32 hex digits, ".tmp"), and a name
# over the usual 255-byte limit is rejected outright by ``os.open`` — so copying
# a long target name whole would fail writes that used to succeed.
_STAGED_NAME_BUDGET = 255 - 38

# The staging name ``write`` publishes from, the predicate that recognises one
# afterwards, and the sweep that removes the orphans.  They sit together because
# they are three halves of one shape: a reader-side pattern that drifted from the
# writer would either miss an orphan or delete a legitimate file.
_STAGED_NAME_TEMPLATE = ".{stem}.{token}.tmp"
_STAGED_NAME_RE = re.compile(r"^\..+\.[0-9a-f]{32}\.tmp$")


def is_staging_name(name: str) -> bool:
    """Whether *name* is a staging file :meth:`Filesystem.write` left behind.

    The 32 hex digits are load-bearing rather than decoration: they are what
    keeps an agent's own ``.notes.tmp`` — or any hand-written ``.tmp`` file — out
    of a sweep that would otherwise delete it.

    Args:
        name: A single path component, not a path.

    Returns:
        True for the ``.<name>.<32 hex digits>.tmp`` shape, False otherwise.
    """
    return _STAGED_NAME_RE.match(name) is not None


def _is_sweepable_orphan(entry: Path, cutoff: float) -> bool:
    """Whether *entry* is a staging file old enough to have been abandoned.

    Args:
        entry: A path found under the workspace root.
        cutoff: The mtime below which a staging file counts as orphaned.

    Returns:
        True only for a regular file carrying the full staging shape and last
        modified before *cutoff*. A failed ``stat`` answers False: an entry this
        process cannot inspect is one it must not delete.
    """
    if not is_staging_name(entry.name):
        return False
    try:
        return entry.is_file() and entry.stat().st_mtime < cutoff
    except OSError:
        return False


def sweep_staging_files(workspace: Filesystem, workspace_path: str) -> None:
    """Delete staging files an interrupted write left behind, anywhere in the tree.

    :meth:`Filesystem.write` publishes by rename from ``.<name>.<32 hex>.tmp`` in
    the target's own directory. A process killed between the two steps leaves one
    behind for good, and **nothing else ever removes one**.

    **It runs once per bind now, not once per team.** It was the ``#Workspace``
    actor's ``on_start``, and the actor is only created when a capability that
    dispatches is enabled (ADR-053 Decision 6) — so leaving it there would mean a
    plain read/write card, the commonest shape there is, never swept a tree at
    all. The price is one ``rglob`` per card bind rather than per team, which is
    the same per-bind tree work ``_seed_resources`` already does on the adjacent
    line of ``observer()``. A once-per-tree marker would be new machinery for a
    janitor, and buying it is not worth a file that survives for ever without it.

    **The ordering it must keep is 29-4's**: it runs *before* anything writes into
    the tree — before the resources are seeded and before the journal's initial
    commit — or the first commit records the orphans and then deletes them.

    The sweep matches the full staging shape, so a user's own ``.notes.tmp``
    survives. Every failure is suppressed: a directory this process cannot clean
    must not stop a team's workspace from binding.

    **A staging file younger than the grace window is left alone**, because it is
    being written *now* and possibly by somebody else: an upload, resource
    seeding, a sandbox run, or — on the multi-worker tiers — another process over
    the same mount. Unlinking such a staged file in the window between
    ``os.open`` and ``os.replace`` turns a healthy write into a refusal. An orphan
    is minutes or a restart old, so no realistic window confuses the two.

    Args:
        workspace: The tree handle, already resolved.
        workspace_path: The resolved three-segment path, for the log line.
    """
    root = workspace.root
    cutoff = time.time() - STAGING_SWEEP_GRACE_S
    staged: list[Path] = []
    with contextlib.suppress(OSError):
        staged = [entry for entry in root.rglob("*") if _is_sweepable_orphan(entry, cutoff)]
    removed = 0
    for entry in staged:
        with contextlib.suppress(OSError):
            entry.unlink()
            removed += 1
    if removed:
        logger.info(
            "Workspace %s: swept %d orphaned staging file(s) at bind",
            workspace_path,
            removed,
        )


class PathEscapeError(PermissionError):
    """A path that resolved outside the workspace root.

    A subclass rather than a new exception so that every existing
    ``except PermissionError`` keeps catching it and nothing outside changes by
    accident. What it buys is the one distinction the workspace could not make
    before: an *escaping path* and an *OS-denied write* both arrive as
    ``PermissionError``, and telling an agent its path escaped the workspace
    when the path is fine and the file is simply not replaceable sends it
    rewriting a correct path for ever.

    The second case stopped being hypothetical with ``workspace_exec``: a run in
    a container writes as another uid, and publication by rename means the host
    process must be able to replace that inode on the next write.
    """


class FileEntry(BaseModel):
    """Metadata for a single filesystem entry inside a workspace."""

    name: str
    is_dir: bool
    size: int  # bytes; 0 for directories


class WriteEntry(BaseModel):
    """One file's contribution to a batch write.

    A model rather than a tuple because it crosses a boundary: the actor builds
    the batch from what a ``multi_edit`` or a ``patch`` computed in memory, and
    hands it to the backend to publish as a unit.

    Attributes:
        path: Workspace-relative path.
        data: The exact bytes to publish there.
    """

    path: str
    data: bytes


@runtime_checkable
class Workspace(Protocol):
    """Protocol that all workspace backends must satisfy."""

    def read(self, path: str) -> bytes: ...

    def read_bytes(self, path: str) -> bytes: ...

    def write(self, path: str, data: bytes) -> None: ...

    def delete(self, path: str) -> None: ...

    def list(self, path: str = "") -> list[FileEntry]: ...

    def mkdir(self, path: str) -> None: ...

    def rmdir(self, path: str, recursive: bool = False) -> None: ...

    def exists(self, path: str) -> bool: ...


class Filesystem:
    """Local filesystem backend for a single team workspace.

    All paths are anchored to ``<base_path>/<workspace_name>``.  Any attempt to
    escape that root (via ``../`` traversal or symlinks that resolve outside) is
    rejected with :exc:`PermissionError`.
    """

    def __init__(self, base_path: str, workspace_name: str) -> None:
        self._root = (Path(base_path) / workspace_name).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        """The resolved absolute root of this workspace tree.

        Read-only, and public because the private attribute was effectively part
        of this class's contract while being spelled as if it were not: fourteen
        call sites across the package reached ``backend._root``, and the one that
        globbed it with a caller-supplied pattern skipped the containment check
        entirely. A reader that needs the tree asks for it here; a reader that
        needs to know whether something is *in* the tree asks :meth:`contains`,
        which is the only place the comparison is written.
        """
        return self._root

    def contains(self, candidate: Path) -> bool:
        """Whether *candidate* lies under the root — the one containment comparison.

        Takes a ``Path`` and answers, where :meth:`resolve_path` takes a
        workspace-relative ``str`` and raises. Two shapes of caller, one rule:
        the glob closures hold already-materialised paths and need a predicate,
        and expressing that through :meth:`resolve_path` would mean computing a
        relative path back to the root only to re-resolve it.

        *candidate* is resolved first, so a symlink inside the tree pointing out
        of it answers ``False``, and so does a path still carrying ``..``.

        The comparison is :meth:`Path.is_relative_to` — **component-wise, never a
        string prefix**. ``…/_id/team-11`` string-starts-with ``…/_id/team-1``
        and is not inside it; a prefix test would hand one principal's agent the
        neighbouring tree as ordinary in-tree activity.

        Args:
            candidate: Any path, resolved or not, absolute or relative to the
                process working directory.

        Returns:
            True when the resolved candidate is the root or lies under it.
        """
        return candidate.resolve().is_relative_to(self._root)

    def resolve_path(self, path: str) -> Path:
        """Resolve *path* relative to the workspace root and validate it.

        Written in terms of :meth:`contains` rather than repeating its
        comparison, because a second copy of this rule is what this package's
        read closures had and is how one of them came to have none at all.

        Args:
            path: A workspace-relative path.

        Returns:
            The resolved absolute path, which need not exist.

        Raises:
            PathEscapeError: if the resolved path escapes the workspace root. It
                is a ``PermissionError``, so existing handlers are unaffected —
                but it lets a caller tell an escaping path apart from an
                OS-level denial on a path that is perfectly legal.
        """
        candidate = self._root / path
        # Twice: on Windows, a directory another writer creates during ``resolve`` makes it
        # answer in the ``\\?\`` form, which never compares as inside the root.
        for _ in range(2):
            resolved = candidate.resolve()
            if self.contains(resolved):
                return resolved
        raise PathEscapeError(f"Path '{path}' escapes workspace root")

    def _resolve_file(self, path: str) -> Path:
        """:meth:`resolve_path` for a file, refusing what cannot be one.

        Checked here because Windows does not name the reason: it reports a
        directory as a permission error, and a path through a file as a missing one.

        Raises:
            IsADirectoryError: if *path* is a directory.
            NotADirectoryError: if a parent of *path* is a file.
            PermissionError: if *path* escapes the workspace root.
        """
        resolved = self.resolve_path(path)
        if resolved.is_dir():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(resolved))
        if not next(parent for parent in resolved.parents if parent.exists()).is_dir():
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(resolved))
        return resolved

    def read(self, path: str) -> bytes:
        """Return the contents of *path* as bytes.

        Raises:
            FileNotFoundError: if the file does not exist.
            IsADirectoryError: if *path* is a directory.
            NotADirectoryError: if a parent of *path* is a file.
            PermissionError: if *path* escapes the workspace root.
        """
        # Resolved before the call: an escaping path is a PermissionError too, and is
        # refused at once.
        return retry_while_open(self._resolve_file(path).read_bytes)

    def read_bytes(self, path: str) -> bytes:
        """Return the raw bytes of *path* with no decoding or pagination.

        Raises:
            FileNotFoundError: if the file does not exist.
            IsADirectoryError: if *path* is a directory.
            NotADirectoryError: if a parent of *path* is a file.
            PermissionError: if *path* escapes the workspace root.
        """
        return self.read(path)

    def write(self, path: str, data: bytes) -> None:
        """Atomically write *data* to *path*, creating missing parent directories.

        The bytes are staged in a temporary file and published with
        :func:`os.replace`, so a concurrent reader resolves the path to either the
        complete previous file or the complete new one — never to a truncated
        prefix.  Agents each hold their own :class:`Filesystem` and run workspace
        calls on their own thread, so nothing else serializes a writer against a
        reader (see ADR-036, *Filesystem.write becomes atomic*).

        The staging file is created **in the target's own directory**, which is
        load-bearing rather than cosmetic: ``os.replace`` is atomic only within a
        single filesystem, and staging under the default temp directory would
        silently degrade to copy-then-unlink wherever that is a separate mount.

        Permission bits are preserved: an existing target keeps its own mode, and
        a new file gets the mode a plain write would have produced under the
        current umask.  ``os.replace`` publishes the staged inode, so its mode
        becomes the target's — left unset, every written file would become 0600.
        Nothing else the old inode carried survives the swap: ownership reverts to
        the writing process, extended attributes are dropped, and a hardlink to
        the old file detaches.  That is inherent to publishing by rename, and it
        matters where the workspace is bind-mounted into a sandbox container
        running as another uid.

        No ``fsync`` is performed.  The guarantee offered here is atomicity for
        concurrent readers on one machine, not durability across a crash.

        Raises:
            IsADirectoryError: if *path* is a directory.
            NotADirectoryError: if a parent of *path* is a file.
            PermissionError: if *path* escapes the workspace root.
        """
        staged, resolved = self._stage(path, data)
        try:
            retry_while_open(lambda: os.replace(staged, resolved))
        except BaseException:
            # Cleanup must not mask the failure that caused it — whatever made the
            # publish fail will often make the unlink fail in the same way.
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
            raise

    def write_many(self, entries: list[WriteEntry]) -> None:
        """Stage **every** entry, then publish every entry.

        This is the one publication mechanism for a batch — ``multi_edit`` and
        ``patch`` both use it, because two publication paths that differ is how
        one of them drifts.  Staging everything first moves the failures that
        actually happen — a permission error, ENOSPC, a path that escapes the
        root — to a point where **nothing** is visible yet: a batch that fails on
        its second file leaves the first file's previous bytes untouched, and
        every staged file is removed on the way out.

        **What this does not offer, stated plainly.**  N renames are not one
        atomic operation, and nothing on POSIX makes them so.  A rename that
        fails *after* an earlier rename in the same batch succeeded leaves that
        earlier file published, and there is no way to take it back from here:
        the previous inode is already gone.  The remaining staged files are
        cleaned up and the exception is re-raised, so the caller — which still
        holds the original bytes it read — is the only party able to attempt a
        restore.  The window is small and the failure mode is rare; a claim of
        atomicity a reader could disprove would be worse than this note.

        Args:
            entries: The files to publish, in order.  An empty list is a no-op.

        Raises:
            IsADirectoryError: if any entry's path is a directory.
            NotADirectoryError: if a parent of any entry's path is a file.
            PermissionError: if any entry's path escapes the workspace root.
            OSError: whatever staging or publishing raised.
        """
        staged: list[tuple[Path, Path]] = []
        try:
            for entry in entries:
                staged.append(self._stage(entry.path, entry.data))
        except BaseException:
            for pending, _ in staged:
                with contextlib.suppress(OSError):
                    pending.unlink(missing_ok=True)
            raise
        for index, (source, target) in enumerate(staged):
            try:
                retry_while_open(lambda: os.replace(source, target))
            except BaseException:
                for pending, _ in staged[index:]:
                    with contextlib.suppress(OSError):
                        pending.unlink(missing_ok=True)
                raise

    def _stage(self, path: str, data: bytes) -> tuple[Path, Path]:
        """Write *data* to a staging file beside *path*, ready to be published.

        Shared by :meth:`write` and :meth:`write_many` so the two cannot drift on
        the details that matter: the staging name ``#Workspace`` sweeps, the
        same-directory placement ``os.replace`` needs, and the mode the target
        keeps.

        Returns:
            The staging file and the resolved target, in that order.

        Raises:
            PermissionError: if *path* escapes the workspace root.
        """
        resolved = self._resolve_file(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        # The ".tmp" suffix is part of the shape three other things match on, and
        # the shape is what makes a staging file recognisable as one: the startup
        # sweep only unlinks a name carrying the full ".<name>.<32 hex>.tmp" form,
        # so a user's own ".notes.tmp" survives; `is_staging_name` is the one
        # definition of it; and the retrieval index's tree walk skips it along
        # with every other dot-prefixed name, so a half-written file is never
        # embedded. (It also kept the file out of the read path's old sidecar
        # rule, which claimed names both starting with "." and ending ".md" —
        # that rule is gone since ADR-045, and the three reasons above are not.)
        stem = resolved.name.encode()[:_STAGED_NAME_BUDGET].decode(errors="ignore")
        staged = resolved.parent / _STAGED_NAME_TEMPLATE.format(stem=stem, token=uuid4().hex)
        try:
            fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _DEFAULT_FILE_MODE)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            if resolved.exists():
                # A mount that fixes the mode refuses chmod to a non-owner (SMB
                # with uid=/file_mode=), and its files all have that mode anyway.
                with contextlib.suppress(PermissionError):
                    shutil.copymode(resolved, staged)
        except BaseException:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
            raise
        return staged, resolved

    def delete(self, path: str) -> None:
        """Delete the file at *path*.

        Raises:
            FileNotFoundError: if the file does not exist.
            IsADirectoryError: if *path* is a directory.
            NotADirectoryError: if a parent of *path* is a file.
            PermissionError: if *path* escapes the workspace root.
        """
        retry_while_open(self._resolve_file(path).unlink)

    def list(self, path: str = "") -> list[FileEntry]:
        """List immediate children of *path* (non-recursive).

        Returns directories first (alphabetically), then files (alphabetically).
        ``size`` is 0 for directories and the file byte count for regular files.

        Raises:
            PermissionError: if *path* escapes the workspace root.
        """
        resolved = self.resolve_path(path) if path else self._root
        entries: list[FileEntry] = []
        dirs: list[FileEntry] = []
        files: list[FileEntry] = []
        for child in resolved.iterdir():
            if child.is_dir():
                dirs.append(FileEntry(name=child.name, is_dir=True, size=0))
            else:
                files.append(FileEntry(name=child.name, is_dir=False, size=child.stat().st_size))
        dirs.sort(key=lambda e: e.name)
        files.sort(key=lambda e: e.name)
        entries = dirs + files
        return entries

    def mkdir(self, path: str) -> None:
        """Create directory *path* and all missing parents within the workspace.

        Idempotent — calling on an existing directory is a no-op.

        Raises:
            PermissionError: if *path* escapes the workspace root.
        """
        resolved = self.resolve_path(path)
        resolved.mkdir(parents=True, exist_ok=True)

    def rmdir(self, path: str, recursive: bool = False) -> None:
        """Remove the directory *path* — empty only, or with everything under it.

        The directory is removed **as named**, never through a symlink: *path* is
        validated through :meth:`resolve_path`, then the unresolved
        ``<root>/<path>`` is what is removed. ``Path.rmdir`` refuses a symlink
        with ``NotADirectoryError`` and ``shutil.rmtree`` refuses one with
        ``OSError``, so a link is never followed to its target — and
        ``shutil.rmtree`` unlinks the links *inside* the tree rather than
        descending into them.

        Raises:
            FileNotFoundError: if the directory does not exist.
            NotADirectoryError: if *path* is not a directory.
            OSError: if *recursive* is False and the directory is not empty.
            PermissionError: if *path* escapes the workspace root.
        """
        self.resolve_path(path)
        target = self._root / path
        # A second try continues with what is left.
        retry_while_open(lambda: shutil.rmtree(target) if recursive else target.rmdir())

    def exists(self, path: str) -> bool:
        """Return ``True`` if *path* exists inside the workspace.

        Directories count as existing — :meth:`Path.exists` is not file-only.

        Raises:
            PermissionError: if *path* escapes the workspace root.
        """
        return self.resolve_path(path).exists()


def _workspaces_root() -> str:
    """The base directory every workspace tree hangs off.

    The ``./workspaces`` default is spelled **here and nowhere else**. Two
    literals that have to agree is this module's own recurring defect — see
    :data:`RESERVED_SCOPES` — and here it would be worse than usual: a metadata
    directory derived from one default and a tree derived from the other would
    not be siblings at all, which is the single property
    :func:`meta_dir_for` exists to hold.
    """
    return os.environ.get("AKGENTIC_WORKSPACES_ROOT", "./workspaces")


def get_workspace(workspace_name: str) -> Filesystem:
    """Return a :class:`Filesystem` for *workspace_name* rooted at the configured base.

    The base path is read from the ``AKGENTIC_WORKSPACES_ROOT`` environment
    variable.  When the variable is unset the default ``./workspaces`` is used.

    Args:
        workspace_name: Team-scoped workspace directory name (e.g. ``"team-1"``).

    Returns:
        A :class:`Filesystem` anchored at ``<AKGENTIC_WORKSPACES_ROOT>/<workspace_name>``.
    """
    return Filesystem(base_path=_workspaces_root(), workspace_name=workspace_name)


def meta_dir_for(workspace_path: str) -> Path:
    """Return the metadata directory belonging to the tree at *workspace_path*.

    A **sibling** of the tree, never a child of it: workspace
    ``<scope>/<kind>/notes`` owns ``<scope>/<kind>/notes.index``, exactly as
    it owns the journal's ``<scope>/<kind>/notes.git``
    (:func:`~akgentic.tool.workspace.journal.git_dir_for`, ADR-051 Decision 9).
    Both land in ``<scope>/<kind>/``, beside the tree, whatever the depth: the
    rule is "sibling of the resolved tree", and it needed no change when the
    kind segment was added.

    **The placement is a containment rule, not a naming preference.**
    :meth:`Filesystem.resolve_path` rejects everything that does not resolve
    inside the root, so a path beside the tree is a path no read capability can
    name — not by ``workspace_list``, not by ``workspace_glob``, not by a
    ``../`` traversal. Inside the tree it would be all of those, and one thing
    worse than the journal already faces: the sandbox mounts the tree, so an
    ``rm -rf`` from a sandboxed run could delete the exec lock guarding *that
    very run* — the lock removed by the thing it exists to serialise, with
    nothing raising.

    **Nothing is created here.** The returned directory does not exist unless
    something else made it; whichever caller first needs it creates it.

    Args:
        workspace_path: The three-segment ``<scope>/<kind>/<leaf>`` path
            :func:`get_workspace` takes — not a resolved root. The scope and
            kind segments are this resolver's own vocabulary, and every caller
            holds the path already.

    Returns:
        The absolute ``<workspaces root>/<scope>/<kind>/<leaf>.index``.
    """
    # Derived in the ``git_dir_for`` shape — resolve the tree, then append the
    # suffix to its name — because two derivations that drift give two metadata
    # directories over one tree. ``_workspaces_root`` is read here and nowhere
    # else on this path: a second copy of the chain, however spelled, is how the
    # sibling stops being a sibling.
    resolved = (Path(_workspaces_root()) / workspace_path).resolve()
    return resolved.parent / f"{resolved.name}{META_DIR_SUFFIX}"


# ---------------------------------------------------------------------------
# The one place a workspace path is derived (ADR-048)
# ---------------------------------------------------------------------------

ANONYMOUS = "anonymous"
"""The ``<scope>`` a principal-less caller lands in.

Not a gap to close: where there is no principal there is no isolation, by
construction. A deployment that supplies no user id gets exactly one scope.
"""

SHARED_SCOPE = "_shared"
"""The ``<scope>`` of every tree a card declares ``workspace_sharable=True``.

The one scope that is not a principal: a tree under it belongs to nobody's
user id, so every principal whose card declares the same kind and leaf reaches
the same tree. Reserved against principals for exactly that reason — see
:data:`RESERVED_SCOPES`.
"""

TEAM_KIND = "_team"
"""The ``<kind>`` of a card that names no workspace: the leaf is the team id."""

ID_KIND = "_id"
"""The ``<kind>`` of a card declaring ``workspace_id``: the leaf is that name."""

METADATA_KIND = "_meta"
"""The ``<kind>`` of a card declaring ``workspace_metadata_keys``.

``_meta`` is a **kind** now, never a scope: it says how the leaf was derived —
from the team's metadata values — and nothing about who may reach the tree. A
metadata tree is per-principal by default like any other; sharing is
``workspace_sharable``'s to declare, not the kind's to imply.
"""

RESERVED_KINDS = frozenset({TEAM_KIND, ID_KIND, METADATA_KIND})
"""The three ``<kind>`` names — refused as a leaf by :func:`leaf_segment`.

**Derived from the three constants, never spelled again**, on the pattern of
``_SIDECAR_SUFFIXES``: two literals that have to agree is the defect this whole
module removes, one scale down.
"""

RESERVED_SCOPES = frozenset({SHARED_SCOPE}) | RESERVED_KINDS
"""Scopes no principal may occupy: the shared scope, and every kind name.

``_shared`` because a principal of that name would **be** the shared cell — its
per-principal ``_shared/_id/notes`` is the shared ``_shared/_id/notes``. The kind
names so that each reserved name means one thing at every position of a path,
which is what lets a reader classify a tree from its shape alone.

**Derived, never spelled again**, for the reason :data:`RESERVED_KINDS` is: a
name renamed in one set and not the other would open a reserved namespace to a
principal, which is a silent isolation failure.

Matched **exactly**, never as a ``_`` prefix. The Azure AD ``sub`` is base64url
and its alphabet includes ``_``, so reserving the whole underscore namespace
would refuse roughly one user in sixty-four at team creation; a 43-character
``sub`` never equals ``_shared``. Matched **case-insensitively**, because macOS
and Windows filesystems are: ``_SHARED/`` and ``_shared/`` are one directory
there.

Case-insensitively means ``casefold()``, not ``lower()``. ``_shared`` spelled
with U+017F LATIN SMALL LETTER LONG S is already lowercase, so ``lower()``
leaves it alone and it would pass; ``casefold()`` maps it onto ``_shared``,
which is also what APFS and NTFS open it as.
"""

SHARED_KINDS_ENV = "AKGENTIC_WORKSPACE_SHARED_KINDS"
"""The platform's permission for shared trees: which kinds may live under ``_shared``.

``workspace_sharable=True`` on a card is a **request**; this variable is the
**permission**. A card asking for a shared tree of a kind not listed here fails
its bind, naming what it asked for and what is permitted, and is never quietly
given a per-principal tree instead (``WorkspaceTool.observer``).

The value is comma-separated bare kind names — ``team``, ``id``, ``meta`` —
compared case-insensitively, with whitespace around each name ignored.
**Unset or empty means none**: a deployment that has never heard of sharing
cannot be given it by a card. See :func:`permitted_shared_kinds` for the parse.

Read by the process that **binds agents** — the worker in a department or
enterprise deployment, the single process in community — and never by the API
server, which calls :func:`resolve_workspace_path` on a catalog write and must
not judge a card against an allow-list that is not the one deciding.
"""

# Token → kind constant, **derived** from the kinds and never spelled again, on
# the pattern of ``_SIDECAR_SUFFIXES`` and ``RESERVED_SCOPES``: the variable
# names a kind as a word, so the token is the kind name without its underscore.
# A fourth kind is permitted by name the day it is added, and no wildcard exists
# to widen silently when it is.
_SHARED_KIND_TOKENS: dict[str, str] = {kind.removeprefix("_"): kind for kind in RESERVED_KINDS}


def permitted_shared_kinds() -> frozenset[str]:
    """The kinds :data:`SHARED_KINDS_ENV` permits under ``_shared``, as kind constants.

    Returns :data:`TEAM_KIND` / :data:`ID_KIND` / :data:`METADATA_KIND`, never
    the tokens: the caller compares against a resolved path's ``<kind>`` segment.

    The value is split on ``,`` and nothing else; each token is stripped, empty
    tokens are skipped, and the rest are compared lower-cased against the bare
    kind names. So ``" id , META "`` permits ``_id`` and ``_meta``, and ``""``,
    ``"  "`` and ``","`` all permit nothing — exactly as unset does.

    **Read at every call, never cached** — no ``functools.cache``, no module
    global, no memo. Once per bind is one environment read and a split. A cache
    is global mutable state that leaks between specs — story 53-1's first
    attempt added one and six mocked specs went red because a real test had
    populated it — and a process can legitimately see the variable change.

    Returns:
        The permitted kind constants; empty when the variable is unset or blank.

    Raises:
        ValueError: If any token is not a kind name — ``metadata``, ``_meta``,
            ``all``, ``*``, or ``id meta`` (one token: the separator is ``,``
            only). One bad token refuses the **whole** value: ``meta,metadata``
            permits nothing rather than ``meta``, because a typo that silently
            permitted half a value would look like a working configuration.
    """
    # A ``""`` default is correct here **only because** unset and empty mean the
    # same thing — none. The two are not always one: a compose file interpolating
    # an unset ``${VAR}`` and a bare ``VAR=`` both arrive as ``""``, and a
    # variable whose empty value would mean something other than its absence has
    # to tell them apart. This one need not.
    raw = os.environ.get(SHARED_KINDS_ENV, "")
    permitted: set[str] = set()
    for written in raw.split(","):
        token = written.strip()
        if not token:
            continue
        # ``lower()``, deliberately not ``casefold()``: this parses a permission, where
        # folding could only grant more than the admin wrote (the reserved-name guards
        # fold because there folding can only refuse more).
        kind = _SHARED_KIND_TOKENS.get(token.lower())
        if kind is None:
            accepted = ", ".join(repr(name) for name in sorted(_SHARED_KIND_TOKENS))
            raise ValueError(
                f"{SHARED_KINDS_ENV} names {token!r}, which is not a workspace kind; "
                f"accepted, comma-separated: {accepted}"
            )
        permitted.add(kind)
    return frozenset(permitted)


# The only shapes that are not a directory name. Everything else — emails, dots
# mid-name, ``+``, ``=``, unicode — is a legal filename and goes in verbatim.
_UNSAFE = re.compile(r"[/\\\x00]")

# The metadata identifier's two separators, and the safe set that keeps them
# unforgeable. Every character outside the set is percent-encoded, so neither
# separator can occur inside a value.
_META_PAIR_SEP = "-"
_META_JOIN_SEP = "__"
_META_SAFE = frozenset(string.ascii_letters + string.digits + ".")

# The usual filesystem limit for a single name, in **bytes** rather than
# characters: a multibyte value blows it well before 255 characters.
_MAX_LEAF_BYTES = 255

# Every sibling directory a workspace owns beside its tree, mapped to what it
# holds — one entry per derivation, each keyed on that derivation's **own**
# constant rather than on a second literal that would have to agree with it.
# ``leaf_segment`` refuses a leaf ending in any of them; see its docstring for
# why a name clash here is a containment failure. The owner is what the refusal
# tells the admin the value would collide with.
_SIDECAR_SUFFIXES = {
    GIT_DIR_SUFFIX: "journal",
    META_DIR_SUFFIX: "index and metadata",
}


def _unusable_as_segment(value: str) -> bool:
    """Whether *value* cannot be a single directory segment.

    The four shapes a scope and a leaf both reject, in one predicate rather than
    two hand-copied guards that must agree except in one detail — which is the
    defect this whole change removes, one scale down.

    ``.`` and ``..`` are covered by the leading-dot test, which also keeps a
    workspace out of the hidden-directory namespace.
    """
    return not value or value.startswith(".") or _UNSAFE.search(value) is not None


def user_segment(user_id: str | None) -> str:
    """The ``<scope>`` segment for a principal — the user id itself (ADR-048 Decision 4).

    No encoding, no digest, no inverse function: every configured producer
    already emits a directory name. The Azure AD ``sub`` is base64url, an
    unauthenticated deployment yields the literal ``anonymous``, a service
    principal's id is a dashed UUID, and the one free-form producer is an
    admin-supplied ``owner_id`` — typically an email, which is a perfectly legal
    filename. Keeping the raw value is also what makes reading the tree back
    against a team's stored ``user_id`` work with no decoding step.

    Args:
        user_id: The owning principal, or ``None`` for an unauthenticated one.

    Returns:
        The scope segment.

    Raises:
        ValueError: If the value cannot be a directory name (empty, leading
            ``.``, or containing ``/``, ``\\`` or NUL), or if it is a reserved
            scope in any letter case. Both are silent isolation failures if
            allowed through: the empty string yields a hidden directory every
            affected user shares, a ``/`` yields a nested path where two
            distinct ids alias, and ``_shared`` lands a principal **in** the
            shared cell — its per-principal ``_shared/_id/notes`` is the shared
            ``_shared/_id/notes``, reachable by every card that declares it.
            The empty case is reachable from an OIDC token carrying no ``sub``
            without anyone misbehaving, and it must still raise. "Any letter
            case" is ``casefold()``, so a long-s ``_shared`` is refused as well
            as ``_SHARED`` — see :data:`RESERVED_SCOPES`.
    """
    principal = ANONYMOUS if user_id is None else user_id
    if _unusable_as_segment(principal):
        raise ValueError(f"user_id is not usable as a workspace directory name: {principal!r}")
    if principal.casefold() in RESERVED_SCOPES:
        raise ValueError(f"user_id may not be a reserved scope: {principal!r}")
    return principal


def leaf_segment(value: str) -> str:
    """The ``<leaf>`` segment — a ``workspace_id``, a team id, or a joined metadata key.

    Like :func:`user_segment` except in what it reserves: a leaf may not be one
    of the three **kind** names (``_team``, ``_id``, ``_meta``), and it may not
    end in ``.git`` or ``.index``. ``_shared`` is not reserved here — it is a
    scope, and a leaf of that name sits at the third position, where it collides
    with nothing.

    A team id is a UUID, so it passes by construction, and a joined metadata
    leaf always contains ``-``, so it never equals a kind name. The guards exist
    for the values that do not pass by construction: a ``workspace_id`` an author
    types by hand, and a joined metadata leaf built out of business data.

    **Why a kind name is refused as a leaf — containment across depths, not a
    collision.** Among three-segment paths a kind-named leaf meets nothing:
    ``alice/_id/_team`` is the only path of that name. What it would reach is a
    tree of a *different depth*. The only shorter path that can contain a
    three-segment tree is ``<scope>/<kind>`` — a two-segment path whose leaf is a
    kind name — and the layout this one replaced accepted exactly that:
    ``workspace_id="_meta"`` resolved to ``alice/_meta``, a legal tree on disk
    which is the **parent** of every ``alice/_meta/*`` tree minted now. An agent
    anchored there reads and writes all of them as ordinary in-tree activity,
    for the reason given below for the suffixes. Refusing kind names as leaves
    means nothing from here on can mint such a path, and keeps each reserved name
    meaning one thing at every position — which is what lets a reader classify a
    tree from its shape. The two-segment layout shipped only in ``akgentic-tool``
    1.8.0 and was never deployed, so no tree of that shape is expected, and none
    is migrated.

    The kind match is **exact** — ``_teams``, ``_ids`` and ``_metadata`` are
    ordinary names — and **case-insensitive**, for the reason the suffix match
    below is.

    **Why these suffixes are a containment failure and not a name clash.** Both
    of a workspace's sidecar directories are *siblings of the tree, in the same
    directory*: ``git_dir_for`` returns ``<root>.git`` and :func:`meta_dir_for`
    returns ``<root>.index``, so ``workspace_id="notes"`` owns
    ``<scope>/_id/notes``, ``<scope>/_id/notes.git`` and
    ``<scope>/_id/notes.index``. A second card declaring
    ``workspace_id="notes.git"`` therefore roots its **tree** at the first
    workspace's **git repository**, and its agent lists, reads, writes and
    deletes inside another workspace's history as ordinary in-tree activity —
    ``Filesystem.resolve_path`` rejects only what resolves *outside* the root,
    and that root is a perfectly real directory. From the other side, the first
    workspace's commits surface as files in the second's tree. Nothing raises.
    It is the same failure the fixed three-segment depth removes, arriving
    through a suffix instead of through a slash.

    ``workspace_id="notes.index"`` is that failure again, over the directory
    holding the exec lock, the document cache and the retrieval index — every
    one of which is placed outside the tree *precisely* so that no agent can
    reach it, and all of which this card would then hold as its own files.

    **Rejecting beats renaming.** No suffix-stripping and no relocate-and-log: a
    deployment that genuinely has a workspace named ``foo.git`` must be told, at
    team creation, in front of the admin who caused it. Silently moving somebody
    else's tree is the failure, not the remedy.

    **The refusal names the collision**, because the message is all the admin
    gets. ``.index`` is an ordinary word, and ``search.index`` is a name somebody
    will type; it is refused because it is where workspace ``search`` keeps its
    exec lock, document records and retrieval index, and the message says so —
    the suffix, the value, and the workspace whose sibling directory it is.

    **The match is case-insensitive** although both derivations only ever emit
    lowercase, because macOS and Windows filesystems are case-insensitive by
    default: ``<scope>/_id/notes.GIT`` and ``<scope>/_id/notes.git`` are one
    directory there, so an exact-match guard would pass the collision straight
    through on the platform most of this is developed on.

    **Both matches use** ``casefold()`` **rather than** ``lower()``, for the
    reason :data:`RESERVED_SCOPES` gives: a letter that is already lowercase but
    folds onto another — U+017F LATIN SMALL LETTER LONG S folds onto ``s`` — is
    unchanged by ``lower()`` and is still one directory with its fold on those
    volumes. No shipped kind name or suffix contains such a letter today; the
    fold is computed once, here, so the first one added is covered with no edit.

    **This does not make the journal's own guard redundant.** ``GitJournal``
    refuses to initialise when the root it was handed ends in ``.git``, and that
    covers the layer this function cannot see: ``Filesystem`` and
    :func:`get_workspace` take a name that never passes through here — which is
    how ``akgentic-infra`` calls them today.

    Args:
        value: The candidate leaf.

    Returns:
        The leaf segment, unchanged.

    Raises:
        ValueError: If the value cannot be a single directory segment, if it is
            a kind name in any letter case, or if it ends in ``.git`` or
            ``.index`` in any letter case — naming the workspace whose sibling
            directory it would collide with.
    """
    if _unusable_as_segment(value):
        raise ValueError(f"workspace leaf is not usable as a directory name: {value!r}")
    folded = value.casefold()
    if folded in RESERVED_KINDS:
        raise ValueError(
            f"workspace leaf may not be {value!r}: it is a reserved kind name, and a "
            "reserved name means one thing at every position of a workspace path"
        )
    for suffix, owner in _SIDECAR_SUFFIXES.items():
        if folded.endswith(suffix):
            # The stem is sliced off the value as written, not off the fold, and
            # ``len(suffix)`` is exact there: the only characters folding to a
            # single letter of ``.git`` or ``.index`` are their ASCII capitals, and
            # no multi-character fold (sharp s to ``ss``, the ``st`` ligature to
            # ``st``) spells two consecutive characters of either suffix.
            raise ValueError(
                f"workspace leaf may not end in {suffix!r}: {value!r} would collide with "
                f"the {owner} directory that the workspace named "
                f"{value[: -len(suffix)]!r} keeps beside its tree"
            )
    return value


# The ``workspace_id`` declaration grammar. One constant for the bound, read by the
# pattern and by the message alike: two ``128`` literals that must agree is this
# module's recurring defect, one scale down.
_MAX_WORKSPACE_ID_CHARS = 128
_WORKSPACE_ID_RE = re.compile(rf"[A-Za-z0-9._-]{{1,{_MAX_WORKSPACE_ID_CHARS}}}")


def validate_workspace_id(workspace_id: str) -> str:
    """The grammar of a ``workspace_id`` — the one a card may declare, and nothing wider.

    **A ``workspace_id`` has one grammar, and it lives on the card.**
    ``WorkspaceTool`` runs this as a field validator, so an id the platform
    cannot serve is refused where its author writes it — at card construction,
    catalog save and team resume — rather than binding, getting a working tree
    for its agents, and then answering 400 on every workspace route.
    ``akgentic-infra``'s route guards its ``?workspace_id=`` leaf selector with
    :func:`leaf_segment` instead, because that selector may also name a metadata
    leaf or a team id.

    **Strict for ``workspace_id`` alone.** 1 to 128 characters, each an ASCII
    letter, a digit, ``.``, ``_`` or ``-``. :func:`leaf_segment` and
    :func:`user_segment` keep their own, wider rules, because a metadata leaf
    carries ``%`` after encoding and a scope carries an email. The charset also
    makes an id immune to case folding by construction: nothing in it folds onto
    anything but its own lowercase.

    It **calls** :func:`leaf_segment` rather than copying it, so every leaf
    rule — unusable segment, kind name, sidecar suffix — applies here by
    construction, and one added later reaches ``workspace_id`` with no edit
    here. The charset is checked first: it is the most useful message for the
    commonest mistake, a space or an accent. ``fullmatch``, never ``match`` or a
    ``^…$`` pattern, because ``$`` matches before a trailing newline and would
    pass ``"notes\\n"``.

    Args:
        workspace_id: The candidate id.

    Returns:
        The id, unchanged — the same object, never normalised.

    Raises:
        ValueError: If the id breaks the charset or the length, naming the value
            and the whole rule; or whatever :func:`leaf_segment` raises for it,
            unwrapped, since each of those names the value and its rule already.
    """
    if _WORKSPACE_ID_RE.fullmatch(workspace_id) is None:
        raise ValueError(
            f"workspace_id {workspace_id!r} is not a valid workspace name: it must be 1 to "
            f"{_MAX_WORKSPACE_ID_CHARS} characters, each a letter A-Z or a-z, a digit, "
            "'.', '_' or '-'"
        )
    return leaf_segment(workspace_id)


def _encode_metadata_value(value: str) -> str:
    """Percent-encode everything outside ``[A-Za-z0-9.]`` (ADR-048 Decision 3).

    Hand-rolled, and it has to be. ``urllib.parse.quote`` cannot implement this:
    its always-safe set is hard-coded as ``ascii_letters + digits + "_.-~"`` and
    **no** argument — ``safe=""`` included — forces ``_``, ``-`` or ``~`` to
    encode. Those are exactly the characters the separators are built from, so
    ``quote`` would leave the join forgeable while looking like it solved the
    problem: a ``customer_id`` of ``ACME__case_id-42`` under ``["customer_id"]``
    would yield the same string as ``["customer_id", "case_id"]`` over ``ACME``
    and ``42``, and two key sets would silently address one tree.
    """
    return "".join(
        char
        if char in _META_SAFE
        else "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))
        for char in value
    )


def _metadata_leaf(keys: list[str], metadata: SerializableBaseModel | None) -> str:
    """Join the declared keys into one segment: ``<key>-<enc(value)>__<key>-<enc(value)>``.

    **Keys stay in declaration order** (ADR-048 Decision 3). The declaration is a
    *sequence*, not a set: it is an ordered refinement path whose first key is the
    coarsest scope, so ``["customer_id", "case_id"]`` yields
    ``customer_id-ACME__case_id-42`` and ``ls <scope>/_meta/`` groups a
    customer's workspaces beside each other instead of scattering them under
    whichever key happened to sort first.

    The trade, stated so nobody reads it as a defect: two cards naming the same
    keys in **different orders** address **different** workspaces. Under the
    sequence model that is honest — they declared different scopes — and unlike a
    silent collision it is visible in the directory name.

    The prefix this creates is a **string** prefix between two *siblings*, never a
    path prefix: ``<scope>/_meta/customer_id-ACME`` and
    ``<scope>/_meta/customer_id-ACME__case_id-42`` are two leaves under one
    ``<scope>/_meta``, and a sibling cannot contain a sibling. The antichain is
    about one path *containing* another and is untouched here.

    Duplicates are removed keeping the **first** occurrence, so a repeated key
    adds no scope and names the tree it named once.

    Every failure below is a hard error, never a fallback to a user path. The
    reasons differ but the shape does not: each fallback would be a *silent*
    isolation failure, and the raise happens at team creation in front of the
    admin who caused it.

    Args:
        keys: The metadata fields the card declared. Non-empty.
        metadata: The team's metadata — plain data, whose type this package
            never learns.

    Returns:
        The joined leaf.

    Raises:
        ValueError: If the team carries no metadata (falling back would silently
            re-home the tree onto a path the card never declared), if a declared
            key is not a field of the model (a typo must not resolve to a tree), if a
            value is ``None`` or empty (``case_id-`` would be a real directory
            shared by every team that left it blank), or if the joined leaf
            exceeds 255 bytes (truncating collides, and a collision here is an
            isolation failure that looks like success).
    """
    # One ordered, deduped list, computed once and used by both the raise below
    # and the join: two spellings of one rule is this module's own recurring
    # defect one scale down. ``dict.fromkeys`` keeps the first occurrence, which
    # is what makes the dedupe stable — ``set`` is what must not appear.
    ordered = list(dict.fromkeys(keys))
    if metadata is None:
        raise ValueError(
            f"workspace_metadata_keys {ordered!r} were declared, but the team "
            "carries no metadata"
        )
    declared = type(metadata).model_fields
    pairs: list[str] = []
    for key in ordered:
        if key not in declared:
            raise ValueError(
                f"workspace_metadata_keys names {key!r}, which is not a field of "
                f"{type(metadata).__name__}"
            )
        value = getattr(metadata, key)
        if value is None or str(value) == "":
            raise ValueError(f"the team's metadata carries no value for {key!r}")
        pairs.append(f"{key}{_META_PAIR_SEP}{_encode_metadata_value(str(value))}")
    leaf = _META_JOIN_SEP.join(pairs)
    if len(leaf.encode("utf-8")) > _MAX_LEAF_BYTES:
        raise ValueError(
            f"the metadata workspace name exceeds {_MAX_LEAF_BYTES} bytes: {leaf!r}"
        )
    return leaf


def resolve_workspace_path(
    *,
    workspace_id: str | None,
    workspace_metadata_keys: list[str],
    team_id: str,
    user_id: str | None,
    metadata: SerializableBaseModel | None,
    workspace_sharable: bool,
) -> PurePosixPath:
    """The workspace's three-segment path. The only place a path is derived.

    ``<scope>`` answers *who may reach this*, ``<kind>`` answers *how was the
    leaf derived*, and ``<leaf>`` answers *which one* — always a discriminator
    unique to one workspace of that kind, never a category:

    ==============================================  =============================
    Card                                            Path
    ==============================================  =============================
    ``WorkspaceTool()``                             ``alice/_team/<team_id>``
    ``WorkspaceTool(workspace_id="notes")``         ``alice/_id/notes``
    ``WorkspaceTool(workspace_metadata_keys=…)``    ``alice/_meta/customer_id-ACME``
    ``… workspace_sharable=True`` (each of above)   ``_shared/<kind>/<leaf>``
    ==============================================  =============================

    ``alice`` is :func:`user_segment` of the principal. Per-principal is the
    default for **every** kind, metadata included; ``workspace_sharable=True``
    swaps the principal for :data:`SHARED_SCOPE` and changes nothing else.

    **Depth is fixed at three, and the invariant that buys is that no workspace
    path is a proper prefix of another.** No path of exactly three segments can
    be a proper prefix of another, because a proper prefix has strictly fewer
    segments. Fixed depth buys the property; two was never load-bearing, only
    fixed. The hazard it removes is **containment**, not collision:
    ``Filesystem.resolve_path`` rejects only paths resolving *outside* the
    root, so a workspace anchored at a parent would read and write everything
    under a child's tree as ordinary in-tree activity, with the per-path write
    gate none the wiser.

    **``workspace_sharable`` is a request.** This resolver honours it for every
    kind; whether a deployment permits a shared tree of a given kind is decided
    by :data:`SHARED_KINDS_ENV`, checked in ``WorkspaceTool.observer`` against
    the path returned here. This resolver **deliberately reads no environment**:
    ``akgentic-infra`` calls it on the stateless API server, whose environment is
    not the one that creates the tree, and a card must not be judged there
    against an allow-list that does not decide.

    The two layout fields are mutually exclusive, enforced at card construction
    rather than by precedence here (ADR-048 Decision 2); ``workspace_sharable``
    is orthogonal to both.

    The leaf rule applied here is :func:`leaf_segment`, **not** the
    ``workspace_id`` grammar. This resolver guards path safety, for every kind. The stricter
    declaration grammar, :func:`validate_workspace_id`, is the card's: it refuses
    a bad id at card construction, so every ``workspace_id`` a production caller
    hands this function has already passed it, and it is deliberately not
    applied a second time here.

    Args:
        workspace_id: The card's named workspace, or ``None`` for the team's own.
        workspace_metadata_keys: The metadata fields keying the workspace. Empty
            for the other two kinds.
        team_id: The owning team, used as the leaf when no name is declared.
        user_id: The owning principal, or ``None`` for an unauthenticated one.
            Not consulted at all when *workspace_sharable* is set.
        metadata: The team's metadata, consulted only when keys are declared.
        workspace_sharable: Whether the tree lives under the shared scope rather
            than under the principal. **Required, with no default**: a caller
            that does not know about sharing must fail here with a
            ``TypeError``, not silently resolve a shared card's tree to a
            per-principal path nobody else can see.

    Returns:
        A relative three-segment path, to be joined to the workspaces root.

    Raises:
        ValueError: On any input that cannot yield a safe three-segment path —
            see :func:`user_segment`, :func:`leaf_segment` and the metadata
            conditions. **Never** a fallback: a raise out of card binding fails
            team creation in front of the admin who caused it, where a fallback
            would silently collapse several principals into one tree.
    """
    if workspace_metadata_keys:
        # Through ``leaf_segment`` like any other leaf, rather than a second
        # suffix check beside it — duplicating a rule is the defect this module
        # exists to remove. ``.`` is inside the encoder's safe set, so a
        # ``customer_id`` of ``x.git`` survives encoding whole and yields the leaf
        # ``customer_id-x.git``, which *is* the journal directory of
        # ``<scope>/_meta/customer_id-x``. The same collision as the hand-typed
        # ``workspace_id="notes.git"``, reached from business data rather than
        # from a card field anybody chose.
        kind, leaf = METADATA_KIND, _metadata_leaf(workspace_metadata_keys, metadata)
    elif workspace_id is not None:
        # Tested against ``None`` rather than for truthiness: a card carrying
        # ``workspace_id=""`` named a workspace and got the name wrong, and
        # falling through to the team id would answer that mistake silently.
        kind, leaf = ID_KIND, workspace_id
    else:
        kind, leaf = TEAM_KIND, team_id
    # The shared scope never consults the principal: a resolver must not refuse
    # on an input it does not use.
    scope = SHARED_SCOPE if workspace_sharable else user_segment(user_id)
    return PurePosixPath(scope) / kind / leaf_segment(leaf)
