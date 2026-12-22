"""A file lock taken with the raw platform primitive, never through ``hold()``.

A spec that held its lock through ``hold()`` could not catch a broken ``hold()``.
Run as a script, it prints ``ACQUIRED`` or ``BLOCKED`` for the path it is given.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    def _lock(handle: int) -> None:
        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)

    def _unlock(handle: int) -> None:
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def raw_lock(path: Path) -> Iterator[None]:
    """Hold *path* exclusively, or raise ``OSError`` at once if it is already held."""
    handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        _lock(handle)
        try:
            yield
        finally:
            _unlock(handle)
    finally:
        os.close(handle)


if __name__ == "__main__":
    try:
        with raw_lock(Path(sys.argv[1])):
            print("ACQUIRED", flush=True)
    except (BlockingIOError, PermissionError):  # what flock and msvcrt raise on contention
        print("BLOCKED", flush=True)
