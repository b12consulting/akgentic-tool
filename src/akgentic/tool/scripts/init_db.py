"""Create the library's tables in Postgres: ``python -m akgentic.tool.scripts.init_db``.

The database is the one of ``DB_CONN_STRING_PERSISTENCE``, as for the scripts of
the sibling packages. Running it again changes nothing.

Exit codes: 0 on success, 2 when the variable is unset or does not start with
``postgresql://``, 1 on any other failure. The password in the variable must be
percent-encoded: the driver's errors quote part of a string it misreads.
"""

from __future__ import annotations

import logging
import os
import sys

_ENV_VAR = "DB_CONN_STRING_PERSISTENCE"
_SCHEME = "postgresql://"

logger = logging.getLogger(__name__)


def main() -> int:
    """Create the tables, and return the exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    # Checked before Nagra sees the value: its own error quotes it, password included.
    dsn = os.environ.get(_ENV_VAR, "")
    if not dsn.startswith(_SCHEME):
        logger.error("%s must be set, and start with '%s'", _ENV_VAR, _SCHEME)
        return 2

    try:
        from akgentic.tool.library.backends.postgres import init_db
    except ImportError as error:
        logger.error('%s. Install with: pip install "akgentic-tool[postgres]"', error)
        return 1

    try:
        init_db(dsn)
    except Exception:
        logger.exception("The library tables could not be created")
        return 1
    logger.info("The library tables are ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
