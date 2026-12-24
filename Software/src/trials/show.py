"""Shows the trials on the page without a living plant, so that looking costs nothing: `python -m src.trials.show`."""

import argparse
from collections.abc import Callable
import logging
from pathlib import Path
import signal
import sys
import threading
from typing import Final

from src.living.web import Website, make_trials_app
from src.utils.logging_config import get_component_logger

from .run import FOLDER

PORT: Final = 8090  # beside the page of the plant itself

logger = get_component_logger(component="trials", name="show", level=logging.INFO)


def main(arguments: list[str] | None = None, *, stop: threading.Event | None = None, tell: Callable[[int], None] | None = None) -> int:
    """Serve on this computer only, until Ctrl+C or `stop`. Return 1 when the port is taken.

    Args:
        arguments: Those of the command line
        stop: Ends it, for tests
        tell: Is told the port once it answers
    """
    parser = argparse.ArgumentParser(prog="python -m src.trials.show", description="Shows the trials, without a living plant.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--folder", type=Path, default=FOLDER, help="where the trials are")
    options = parser.parse_args(arguments)
    if stop is None:
        stop = threading.Event()
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: stop.set())
    try:
        site = Website(make_trials_app(options.folder.expanduser()), "127.0.0.1", options.port)
    except (OSError, SystemExit) as error:  # the web library itself exits when a port is taken
        logger.error("cannot serve on port %s: %s", options.port, error)  # noqa: TRY400 - the text says all
        return 1
    site.start()
    logger.info("trials at http://127.0.0.1:%s/#trials", site.port)
    if tell:
        tell(site.port)
    stop.wait()
    site.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
