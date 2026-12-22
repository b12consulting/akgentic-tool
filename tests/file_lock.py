"""Ask whether a file is locked, with a raw ``flock`` and never through ``hold()``.

A spec that probed through ``hold()`` could not catch a broken ``hold()``. Run as a
script, it prints ``ACQUIRED`` or ``BLOCKED`` for the path it is given.
"""

from __future__ import annotations

import fcntl
import os
import sys

if __name__ == "__main__":
    handle = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("ACQUIRED", flush=True)
    except BlockingIOError:
        print("BLOCKED", flush=True)
