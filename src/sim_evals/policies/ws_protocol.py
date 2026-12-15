"""Minimal websocket client for the RoboArena / DreamZero policy protocol.

Wire format (msgpack + msgpack_numpy, shared by upstream DreamZero
``socket_test_optimized_AR.py``, our ``server/dreamzero_instrumented.py`` and
vLLM-Omni's ``/v1/realtime/robot/openpi`` route):

* on connect the server sends one metadata frame (its PolicyServerConfig);
* each request is a dict with ``endpoint`` = ``"infer"`` or ``"reset"``;
* ``infer`` returns an ``(N, 8)`` array (stock servers) or a dict with
  ``actions`` (+ ``debug`` from the instrumented server);
* a ``str`` reply is a server-side traceback.

The openpi ``WebsocketClientPolicy`` does *not* send ``endpoint`` and so does
not work against these servers.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import websockets.exceptions
import websockets.sync.client
from openpi_client import msgpack_numpy

log = logging.getLogger(__name__)


class PolicyServerError(RuntimeError):
    pass


class RoboArenaWsClient:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        path: str = "",
        connect_timeout_s: float = 600.0,
    ) -> None:
        # path="" for upstream / instrumented server,
        # path="/v1/realtime/robot/openpi" for vLLM-Omni.
        self.uri = f"ws://{host}:{port}{path}"
        self._packer = msgpack_numpy.Packer()
        self._ws, self.server_metadata = self._connect(connect_timeout_s)

    def _connect(self, timeout_s: float):
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                ws = websockets.sync.client.connect(
                    self.uri, compression=None, max_size=None, open_timeout=30,
                    ping_interval=60, ping_timeout=600,
                )
                meta = msgpack_numpy.unpackb(ws.recv())
                log.info("connected to %s, server metadata: %s", self.uri, meta)
                return ws, meta
            except (OSError, websockets.exceptions.InvalidHandshake) as e:
                if time.monotonic() > deadline:
                    raise
                log.info("waiting for policy server at %s (%s)", self.uri, e)
                time.sleep(5)

    def _call(self, payload: dict[str, Any]) -> Any:
        self._ws.send(self._packer.pack(payload))
        resp = self._ws.recv()
        if isinstance(resp, str):
            # upstream returns the plain string "reset successful" for reset
            if payload.get("endpoint") == "reset" and "reset successful" in resp:
                return resp
            raise PolicyServerError(f"policy server error:\n{resp}")
        return msgpack_numpy.unpackb(resp)

    def infer(self, obs: dict[str, Any]) -> Any:
        return self._call({**obs, "endpoint": "infer"})

    def reset(self, info: dict[str, Any] | None = None) -> Any:
        return self._call({**(info or {}), "endpoint": "reset"})

    def close(self) -> None:
        self._ws.close()
