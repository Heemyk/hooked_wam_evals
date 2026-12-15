"""pi0 / pi0.5 DROID joint-position client (openpi websocket protocol).

Control-case VLA. Serve with openpi, e.g.:
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
      --policy.config=pi05_droid_jointpos_polaris --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
"""

from __future__ import annotations

import numpy as np
from openpi_client import image_tools, websocket_client_policy

from .base import ChunkedPolicy


class OpenPIJointPosClient(ChunkedPolicy):
    def __init__(self, host: str = "localhost", port: int = 8000, open_loop_horizon: int = 8):
        super().__init__(open_loop_horizon=open_loop_horizon)
        self.client = websocket_client_policy.WebsocketClientPolicy(host, port)

    @property
    def metadata(self) -> dict:
        return {"policy": "openpi_jointpos", "server_metadata": self.client.get_server_metadata(),
                "open_loop_horizon": self.open_loop_horizon}

    def _query(self, o, instruction, chunk_index):
        imgs = {
            "observation/exterior_image_1_left": image_tools.resize_with_pad(o["ext1"], 224, 224),
            "observation/wrist_image_left": image_tools.resize_with_pad(o["wrist"], 224, 224),
        }
        req = {**imgs, "observation/joint_position": o["joint_position"],
               "observation/gripper_position": o["gripper_position"], "prompt": instruction}
        return np.asarray(self.client.infer(req)["actions"]), imgs, {}, {}

    def close(self) -> None:
        pass
