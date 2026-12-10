"""``workspace_grep`` has one engine and one contract.

The search runs in-process with Python ``re``; nothing reaches for a binary that
one image has and another lacks. Each class below pins one clause of the
contract the tool's docstring states to the model:

1. the syntax is Python ``re``;
2. every regular file under the search root matching ``include`` is searched,
   except anything under a ``.git`` directory and binary files (a NUL byte in
   the first 8 KiB); hidden files are searched and ``.gitignore`` is not read;
3. a candidate resolving outside the tree is dropped before it is read, so it
   never spends the budget;
4. newest-modified file first, ties by workspace-relative path, lines in file
   order;
5. ``max_results`` is a total across files and every line is cut to
   ``max_line_length``;
6. a further match past the cap appends one truncation line and stops the walk.

The contract is driven through ``_render_grep`` — the one rendering the tool and
the ``/workspace_grep`` command share — so each spec sets its own caps. The
no-process spec drives a bound card instead, so the whole closure path is under
the patch. Every spec checks its own bait before the answer: an empty answer
from a typo'd fixture path must not pass.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn
from unittest.mock import patch

import pytest

from akgentic.tool.workspace.read import _render_grep
from akgentic.tool.workspace.tool import WorkspaceTool
from akgentic.tool.workspace.workspace import Filesystem
from tests.workspace.conftest import read, tool_named

NOTE = "[... truncated: showing first {n} matches; narrow pattern, path or include ...]"


@pytest.fixture
def fs(tmp_path: Path) -> Filesystem:
    """A workspace one level below ``tmp_path``, so a file can sit *beside* it."""
    return Filesystem(str(tmp_path / "base"), "ws")


def plant(root: Path, relative: str, body: bytes | str, mtime: float | None = None) -> Path:
    """Write *body* at *relative* under *root*, optionally pinning its mtime."""
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, str):
        target.write_text(body, encoding="utf-8")
    else:
        target.write_bytes(body)
    if mtime is not None:
        os.utime(target, (mtime, mtime))
    return target


def grep(
    fs: Filesystem,
    pattern: str,
    path: str = "",
    include: str = "",
    max_results: int = 100,
    max_line_len: int = 2000,
) -> str:
    return _render_grep(fs, pattern, path, include, max_results, max_line_len)


def read_spy() -> tuple[list[Path], Callable[[Path], bytes]]:
    """A ``Path.read_bytes`` replacement that records each path, then delegates.

    A plain function rather than a callable object: only a function binds as a
    method when patched onto the class.
    """
    original = Path.read_bytes
    paths: list[Path] = []

    def spy(self: Path) -> bytes:
        paths.append(self)
        return original(self)

    return paths, spy


# ---------------------------------------------------------------------------
# AC1 — one engine, nothing spawns a process
# ---------------------------------------------------------------------------


class TestOneEngine:
    def test_grep_never_spawns_a_process(
        self,
        wired_card: WorkspaceTool,
        workspace_tree: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        planted = plant(workspace_tree, "src/a.txt", "TOKEN here\nnope\n")
        assert planted.read_text(encoding="utf-8").startswith("TOKEN")

        def _forbidden(*_args: object, **_kwargs: object) -> NoReturn:
            raise AssertionError("workspace_grep started a process")

        monkeypatch.setattr(subprocess, "run", _forbidden)
        monkeypatch.setattr(subprocess, "Popen", _forbidden)

        answer = tool_named(wired_card, "workspace_grep")("TOKEN")

        assert answer == "src/a.txt:1: TOKEN here"


# ---------------------------------------------------------------------------
# AC2 — the syntax is Python ``re``
# ---------------------------------------------------------------------------


class TestSyntax:
    def test_a_lookbehind_pattern_matches(self, fs: Filesystem) -> None:
        planted = plant(fs.root, "a.txt", "foobar\nbazbar\n")
        assert planted.is_file()

        assert grep(fs, "(?<=foo)bar") == "a.txt:1: foobar"


# ---------------------------------------------------------------------------
# AC3 — which files are searched
# ---------------------------------------------------------------------------


class TestWhichFiles:
    def test_git_directories_are_skipped_at_any_depth(self, fs: Filesystem) -> None:
        baits = [
            plant(fs.root, ".git/config", "TOKEN in git\n"),
            plant(fs.root, "vendor/lib/.git/HEAD", "TOKEN in nested git\n"),
            plant(fs.root, "vendor/lib/.git/refs/heads/main", "TOKEN deep in nested git\n"),
        ]
        plant(fs.root, "src/a.txt", "TOKEN kept\n")
        assert all("TOKEN" in bait.read_text(encoding="utf-8") for bait in baits)

        assert grep(fs, "TOKEN") == "src/a.txt:1: TOKEN kept"

    def test_a_git_path_searches_nothing(self, fs: Filesystem) -> None:
        bait = plant(fs.root, ".git/config", "TOKEN in git\n")
        assert bait.is_file()

        assert grep(fs, "TOKEN", path=".git") == "No matches found."

    def test_a_nul_in_the_first_8_kib_marks_a_file_binary(self, fs: Filesystem) -> None:
        bait = plant(fs.root, "blob.dat", b"TOKEN line\n\x00rest\n")
        assert b"TOKEN" in bait.read_bytes()

        assert grep(fs, "TOKEN") == "No matches found."

    def test_a_nul_after_the_first_8_kib_does_not(self, fs: Filesystem) -> None:
        body = b"TOKEN line\n" + b"x" * 8192 + b"\x00\n"
        bait = plant(fs.root, "late.dat", body)
        assert bait.read_bytes().index(b"\x00") >= 8192

        assert grep(fs, "TOKEN") == "late.dat:1: TOKEN line"

    def test_the_binary_sniff_ends_exactly_at_8_kib(self, fs: Filesystem) -> None:
        """Byte 8191 is the last one sniffed, byte 8192 the first one not."""
        head = b"TOKEN line\n"
        filler = b"x" * (8191 - len(head))
        last_in = plant(fs.root, "last_in.dat", head + filler + b"\x00\n", mtime=2000)
        first_out = plant(fs.root, "first_out.dat", head + filler + b"x\x00\n", mtime=1000)
        assert last_in.read_bytes().index(b"\x00") == 8191
        assert first_out.read_bytes().index(b"\x00") == 8192

        assert grep(fs, "TOKEN") == "first_out.dat:1: TOKEN line"

    def test_gitignore_is_not_honoured(self, fs: Filesystem) -> None:
        plant(fs.root, ".gitignore", "ignored.txt\n")
        bait = plant(fs.root, "ignored.txt", "TOKEN ignored\n")
        assert bait.is_file()

        assert grep(fs, "TOKEN") == "ignored.txt:1: TOKEN ignored"

    def test_hidden_files_are_searched(self, fs: Filesystem) -> None:
        bait = plant(fs.root, ".env.example", "TOKEN=hidden\n")
        assert bait.is_file()

        assert grep(fs, "TOKEN") == ".env.example:1: TOKEN=hidden"


# ---------------------------------------------------------------------------
# AC4 — containment before counting
# ---------------------------------------------------------------------------


class TestContainmentBeforeCounting:
    def _escape_tree(self, fs: Filesystem, tmp_path: Path) -> tuple[Path, Path]:
        """An escaping link to the newest file, and an older in-tree match."""
        outside = plant(tmp_path, "outside.txt", "TOKEN outside\n", mtime=3000)
        assert not fs.contains(outside)
        link = fs.root / "escape.txt"
        link.symlink_to(outside)
        assert link.read_text(encoding="utf-8") == "TOKEN outside\n"
        plant(fs.root, "real.txt", "TOKEN real\n", mtime=1000)
        return outside, link

    def test_an_escaping_symlink_does_not_spend_the_budget(
        self, fs: Filesystem, tmp_path: Path
    ) -> None:
        self._escape_tree(fs, tmp_path)

        assert grep(fs, "TOKEN", max_results=1) == "real.txt:1: TOKEN real"

    def test_an_escaping_symlink_is_never_read(self, fs: Filesystem, tmp_path: Path) -> None:
        outside, link = self._escape_tree(fs, tmp_path)
        reads, spy = read_spy()

        with patch.object(Path, "read_bytes", spy):
            answer = grep(fs, "TOKEN")

        assert answer == "real.txt:1: TOKEN real"
        assert fs.root / "real.txt" in reads  # the spy saw the reads
        assert link not in reads
        assert outside not in reads
        assert outside.resolve() not in reads

    def test_an_in_tree_symlink_to_an_in_tree_file_is_kept(self, fs: Filesystem) -> None:
        plant(fs.root, "real.txt", "TOKEN real\n")
        link = fs.root / "link.txt"
        link.symlink_to(fs.root / "real.txt")
        assert link.read_text(encoding="utf-8") == "TOKEN real\n"

        assert grep(fs, "TOKEN") == "link.txt:1: TOKEN real\nreal.txt:1: TOKEN real"

    @pytest.mark.timeout(10)
    def test_a_symlinked_directory_loop_terminates(self, fs: Filesystem) -> None:
        plant(fs.root, "sub/a.txt", "TOKEN looped\n")
        loop = fs.root / "sub" / "loop"
        loop.symlink_to("..", target_is_directory=True)
        assert (loop / "sub" / "a.txt").is_file()

        answer = grep(fs, "TOKEN")

        assert answer.count("sub/a.txt:1:") == 1
        assert answer == "sub/a.txt:1: TOKEN looped"


# ---------------------------------------------------------------------------
# AC5 — order
# ---------------------------------------------------------------------------


class TestOrder:
    def test_files_are_newest_first_and_ties_go_by_path(self, fs: Filesystem) -> None:
        plant(fs.root, "old.txt", "TOKEN old\n", mtime=1000)
        plant(fs.root, "b.txt", "TOKEN b\n", mtime=2000)
        plant(fs.root, "a.txt", "TOKEN a one\nnope\nTOKEN a two\n", mtime=2000)
        plant(fs.root, "new.txt", "TOKEN new\n", mtime=3000)
        assert (fs.root / "a.txt").stat().st_mtime == (fs.root / "b.txt").stat().st_mtime

        assert grep(fs, "TOKEN") == (
            "new.txt:1: TOKEN new\n"
            "a.txt:1: TOKEN a one\n"
            "a.txt:3: TOKEN a two\n"
            "b.txt:1: TOKEN b\n"
            "old.txt:1: TOKEN old"
        )

    def test_a_form_feed_does_not_shift_the_line_from_workspace_read(
        self, wired_card: WorkspaceTool, workspace_tree: Path
    ) -> None:
        """A grep line number is the line ``workspace_read`` shows, ``\\f`` or not."""
        plant(workspace_tree, "deck.md", "title\x0cTOKEN first\nTOKEN after\n")

        answer = tool_named(wired_card, "workspace_grep")("after")
        # ``split("\n")``, not ``splitlines()``: the latter breaks on the ``\f`` too.
        gutter = read(wired_card, "deck.md").split("\n")

        assert answer == "deck.md:2: TOKEN after"
        assert gutter[1] == f"{2:<6}TOKEN after"


# ---------------------------------------------------------------------------
# AC6 — caps
# ---------------------------------------------------------------------------

_LONG = "TOKEN " + "x" * 4998


def _issue_tree(fs: Filesystem) -> None:
    """The issue's reproduction: 20 files x 3 matching lines, one 5,004 chars long."""
    for i in range(20):
        plant(fs.root, f"f{i:02d}.txt", f"TOKEN {i} a\n{_LONG}\nTOKEN {i} c\n", mtime=1000 + i)
    assert len(_LONG) == 5004
    assert len(list(fs.root.glob("f*.txt"))) == 20


class TestCaps:
    def test_max_results_is_a_total_across_files(self, fs: Filesystem) -> None:
        _issue_tree(fs)

        assert grep(fs, "TOKEN", max_results=5, max_line_len=100) == "\n".join(
            [
                "f19.txt:1: TOKEN 19 a",
                f"f19.txt:2: {_LONG[:100]}",
                "f19.txt:3: TOKEN 19 c",
                "f18.txt:1: TOKEN 18 a",
                f"f18.txt:2: {_LONG[:100]}",
                NOTE.format(n=5),
            ]
        )

    def test_every_returned_line_is_cut_to_max_line_length(self, fs: Filesystem) -> None:
        _issue_tree(fs)

        answer = grep(fs, "TOKEN", max_results=5, max_line_len=100)
        contents = [line.split(": ", 1)[1] for line in answer.splitlines()[:-1]]

        assert len(contents) == 5
        assert all(len(content) <= 100 for content in contents)
        assert [len(c) for c in contents if c.startswith("TOKEN xxx")] == [100, 100]


# ---------------------------------------------------------------------------
# AC7 — truncation note and early stop
# ---------------------------------------------------------------------------


class TestTruncation:
    def test_a_further_match_appends_the_note(self, fs: Filesystem) -> None:
        plant(fs.root, "a.txt", "TOKEN 1\nTOKEN 2\nTOKEN 3\n")

        assert grep(fs, "TOKEN", max_results=2) == (
            f"a.txt:1: TOKEN 1\na.txt:2: TOKEN 2\n{NOTE.format(n=2)}"
        )

    def test_exactly_max_results_matches_has_no_note(self, fs: Filesystem) -> None:
        plant(fs.root, "a.txt", "TOKEN 1\nTOKEN 2\n")

        assert grep(fs, "TOKEN", max_results=2) == "a.txt:1: TOKEN 1\na.txt:2: TOKEN 2"

    def test_the_search_stops_at_the_first_match_past_the_cap(self, fs: Filesystem) -> None:
        for i in range(10):
            plant(fs.root, f"f{i}.txt", f"TOKEN {i}\n", mtime=1000 + i)
        reads, spy = read_spy()

        with patch.object(Path, "read_bytes", spy):
            answer = grep(fs, "TOKEN", max_results=1)

        assert answer == f"f9.txt:1: TOKEN 9\n{NOTE.format(n=1)}"
        assert 1 <= len(reads) <= 2


# ---------------------------------------------------------------------------
# AC8 — robustness
# ---------------------------------------------------------------------------


class TestRobustness:
    def test_a_file_that_vanishes_before_stat_is_skipped(self, fs: Filesystem) -> None:
        plant(fs.root, "gone.txt", "TOKEN gone\n")
        plant(fs.root, "kept.txt", "TOKEN kept\n")
        original_stat = Path.stat
        refused: list[str] = []

        def flaky_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if self.name == "gone.txt":
                refused.append(self.name)
                raise FileNotFoundError(self)
            return original_stat(self, follow_symlinks=follow_symlinks)

        with patch.object(Path, "stat", flaky_stat):
            answer = grep(fs, "TOKEN")

        assert refused  # the patch was reached
        assert answer == "kept.txt:1: TOKEN kept"

    def test_a_symlink_loop_in_the_tree_is_skipped(self, fs: Filesystem) -> None:
        """One self-referential link must not take down every search of the tree."""
        plant(fs.root, "kept.txt", "TOKEN kept\n")
        loop = fs.root / "loop.txt"
        loop.symlink_to("loop.txt")
        assert loop.is_symlink()
        with pytest.raises(OSError):
            loop.stat()

        assert grep(fs, "TOKEN") == "kept.txt:1: TOKEN kept"
