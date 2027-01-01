"""The library and its YAML backend import without the ``mongo`` and ``postgres`` extras."""

from __future__ import annotations

import subprocess
import sys

_BLOCK_AND_IMPORT = """
import sys

DRIVERS = {"pymongo", "nagra", "psycopg"}


class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in DRIVERS:
            raise ModuleNotFoundError(name)


sys.meta_path.insert(0, Blocker())

import akgentic.tool.library
import akgentic.tool.library.backends.yaml

for backend in ("mongo", "postgres"):
    try:
        __import__(f"akgentic.tool.library.backends.{backend}")
    except ModuleNotFoundError as error:
        assert str(error) in DRIVERS, error
    else:
        raise AssertionError(f"the driver of {backend} was not blocked")
"""


def test_the_library_imports_without_the_drivers() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK_AND_IMPORT], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
