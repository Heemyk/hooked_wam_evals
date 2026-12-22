"""DreamZero-DROID client.

Matches the reference client in dreamzero0/dreamzero ``eval_utils/run_sim_eval.py``
(and vLLM-Omni ``droid_sim_eval_client.py``): 3 cameras resized-with-pad to
180x320, absolute joint positions, a fresh ``session_id`` per episode (the server
resets its KV cache / frame buffer when the session id changes), and
``open_loop_horizon=8`` of the 24 returned actions executed per query.

Research extension: if the server is ``server/dreamzero_instrumented.py``, each
request carries ``dz_control`` with per-chunk video/action noise seeds and a
``record`` flag. Upstream's ``_convert_observation`` only reads known keys, so
the extra key is harmless there but also *ignored* (noise stays seed 1140).
Against vLLM-Omni (not verified to tolerate extra keys) use ``instrumented=False``.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from enum import StrEnum

import numpy as np
from openpi_client import image_tools

from .base import ChunkedPolicy, QueryResult
from .ws_protocol import RoboArenaWsClient

DZ_H, DZ_W = 180, 320


class NoiseMode(StrEnum):
    per_chunk = "per_chunk"  # fresh seeds per (episode, chunk, stream): noise is a controlled variable
    fixed = "fixed"  # one seed for every chunk and both streams (stock DreamZero uses 1140)


def derive_seed(*parts: object) -> int:
    """Stable 31-bit seed from arbitrary parts (episode seed, chunk idx, stream)."""
    h = hashlib.blake2b(repr(parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class DreamZeroClient(ChunkedPolicy):
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        path: str = "",
        open_loop_horizon: int = 8,
        instrumented: bool = True,
        record_activations: bool = True,
        noise: NoiseMode = NoiseMode.per_chunk,
        fixed_noise_seed: int = 1140,
        cfg_scales: tuple[float, ...] = (5.0,),  # guidance strength per variant (DreamZero default 5)
    ) -> None:
        super().__init__(open_loop_horizon=open_loop_horizon)
        self.client = RoboArenaWsClient(host, port, path)
        self.instrumented = instrumented
        self.record_activations = record_activations
        self.noise = noise
        self.fixed_noise_seed = fixed_noise_seed
        if not cfg_scales:
            raise ValueError("cfg_scales needs at least one strength")
        self.cfg_scales = tuple(cfg_scales)
        self.cfg_scale = self.cfg_scales[0]  # the current episode's strength
        self._session_id = str(uuid.uuid4())
        self._episode_seed = 0

    @property
    def metadata(self) -> dict:
        return {
            "policy": "dreamzero",
            "uri": self.client.uri,
            "server_metadata": self.client.server_metadata,
            "open_loop_horizon": self.open_loop_horizon,
            "instrumented": self.instrumented,
            "noise": self.noise.value,
            "fixed_noise_seed": self.fixed_noise_seed,
            "cfg_scales": list(self.cfg_scales),
        }

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def n_variants(self) -> int:
        return len(self.cfg_scales)

    def variant_info(self, variant: int) -> dict:
        return {"cfg_scale": self.cfg_scales[variant]}

    def _on_reset(self, episode_seed: int, variant: int) -> None:
        self._episode_seed = episode_seed
        self.cfg_scale = self.cfg_scales[variant]
        self._session_id = str(uuid.uuid4())

    def _query(self, o: dict[str, np.ndarray], instruction: str, chunk_index: int) -> QueryResult:
        t0 = time.perf_counter()
        imgs = {
            "observation/exterior_image_0_left": image_tools.resize_with_pad(o["ext1"], DZ_H, DZ_W),
            "observation/exterior_image_1_left": image_tools.resize_with_pad(o["ext2"], DZ_H, DZ_W),
            "observation/wrist_image_left": image_tools.resize_with_pad(o["wrist"], DZ_H, DZ_W),
        }
        req = {
            **imgs,
            "observation/joint_position": o["joint_position"],
            "observation/cartesian_position": np.zeros((6,), dtype=np.float64),  # unused by DZ
            "observation/gripper_position": o["gripper_position"],
            "prompt": instruction,
            "session_id": self.session_id,
        }
        control: dict[str, object] = {"session_id": self.session_id}
        if self.instrumented:
            match self.noise:
                case NoiseMode.fixed:
                    vs = as_ = self.fixed_noise_seed
                case NoiseMode.per_chunk:
                    vs = derive_seed(self._episode_seed, chunk_index, "video")
                    as_ = derive_seed(self._episode_seed, chunk_index, "action")
            control.update(video_seed=vs, action_seed=as_, record=self.record_activations,
                           chunk_index=chunk_index, cfg_scale=self.cfg_scale)
            req["dz_control"] = control
        t1 = time.perf_counter()
        resp = self.client.infer(req)
        t2 = time.perf_counter()
        # instrumented server returns {"actions", "debug"}; stock servers return the bare array
        actions, debug = (resp["actions"], resp["debug"]) if isinstance(resp, dict) else (resp, {})
        # rpc_s minus the server's own total (debug["timing"]["total_s"]) = wire + (de)serialisation
        state = {"joint_position": req["observation/joint_position"],
                 "gripper_position": req["observation/gripper_position"]}
        return QueryResult(np.asarray(actions), imgs, control, debug, {"prep_s": t1 - t0, "rpc_s": t2 - t1},
                           state)

    def close(self) -> None:
        self.client.close()
