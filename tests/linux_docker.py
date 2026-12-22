"""Whether a Docker daemon that runs Linux containers answers.

GitHub's Windows runners have a daemon, but it runs Windows containers only.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest


def _available() -> bool:
    """Bounded, so a dead socket cannot hang the collection."""
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "info", "--format", "{{.OSType}}"], capture_output=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0 and probe.stdout.strip() == b"linux"


needs_linux_docker = pytest.mark.skipif(
    not _available(), reason="needs a Docker daemon that runs Linux containers"
)
