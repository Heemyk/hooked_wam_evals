"""Isaac Sim app lifecycle for entry scripts.

Two Isaac quirks this handles:
1. The Kit app must be launched before any isaaclab/omni/pxr module (other than isaaclab.app)
   is imported, so entry scripts launch first and import Isaac-dependent modules afterwards.
2. ``app.close()`` hard-exits the process with status 0. An exception that reaches a
   ``finally: app.close()`` therefore vanishes, traceback and failure status included.
   On error we log the traceback and ``os._exit(1)`` instead.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from isaaclab.app import AppLauncher

log = logging.getLogger(__name__)


@contextmanager
def isaac_app(headless: bool = True, device: str = "cuda:0") -> Iterator[object]:
    # Isaac Lab 3: headless unless a Kit visualizer is requested.
    app = AppLauncher(enable_cameras=True, kit_visualizer=not headless, device=device).app
    try:
        yield app
    except BaseException:
        log.exception("failed inside the Isaac app")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
