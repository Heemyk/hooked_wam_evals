"""DreamZero-DROID client.

Matches the reference client in dreamzero0/dreamzero ``eval_utils/run_sim_eval.py``
(and vLLM-Omni ``droid_sim_eval_client.py``): 3 cameras resized-with-pad to
180x320, absolute joint positions, a fresh ``session_id`` per episode (the server
resets its KV cache / frame buffer when the session id changes), and
``open_loop_horizon=8`` of the 24 returned actions executed per query.

Research extension: if the server is ``server/dreamzero_instrumented.py``, each
request carries ``dz_control`` with per-chunk video/action noise seeds, a ``record``
flag, and the per-episode research settings (``DZSettings``). Upstream's
``_convert_observation`` only reads known keys, so the extra key is harmless there but
also *ignored*. Against vLLM-Omni (not verified to tolerate extra keys) use
``instrumented=False``.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from openpi_client import image_tools

from .base import ChunkedPolicy, QueryResult
from .ws_protocol import RoboArenaWsClient

DZ_H, DZ_W = 180, 320


class NoiseMode(StrEnum):
    per_chunk = "per_chunk"  # fresh seeds per (episode, chunk, stream): noise is a controlled variable
    fixed = "fixed"  # one seed for every chunk and both streams (stock DreamZero uses 1140)


@dataclass(frozen=True)
class DZSettings:
    """Per-episode server settings (one policy variant).

    clamp: closed-loop video clamping (E3). Every chunk queries twice from the same session
      state: the base instruction records its video plan, then the episode's instruction replays
      that plan, so only the action stream sees the modifier. The replay's actions are executed.
    mod_w: modifier-only guidance (E4). The query uses the base instruction as the prompt and the
      episode's instruction as the third branch, with weight mod_w on (v_{l+mod} - v_l).
      mod_target "both" applies the same weight to the action velocity too.
    """

    cfg_scale: float = 5.0
    clamp: bool = False
    mod_w: float | None = None
    mod_target: Literal["video", "both"] = "video"

    def __post_init__(self) -> None:
        if self.clamp and self.mod_w is not None:
            raise ValueError("clamp and mod_w can't be combined")
        if self.mod_w is not None and self.cfg_scale == 0:
            raise ValueError("mod_w needs a nonzero cfg_scale")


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
        record_every: int = 1,
        noise: NoiseMode = NoiseMode.per_chunk,
        fixed_noise_seed: int = 1140,
        settings: tuple[DZSettings, ...] = (DZSettings(),),  # one per variant, paired on the seed
    ) -> None:
        super().__init__(open_loop_horizon=open_loop_horizon)
        self.client = RoboArenaWsClient(host, port, path)
        self.instrumented = instrumented
        self.record_activations = record_activations
        self.record_every = max(1, record_every)
        self.noise = noise
        self.fixed_noise_seed = fixed_noise_seed
        if not settings:
            raise ValueError("settings needs at least one variant")
        if not instrumented and any(s != DZSettings() for s in settings):
            raise ValueError("research settings need the instrumented server")
        self.settings = tuple(settings)
        self.current = self.settings[0]
        self._session_id = str(uuid.uuid4())
        self._episode_seed = 0
        self._base_instruction: str | None = None

    @classmethod
    def from_cfg_scales(cls, *args, cfg_scales: tuple[float, ...] = (5.0,), **kw) -> DreamZeroClient:
        return cls(*args, settings=tuple(DZSettings(cfg_scale=w) for w in cfg_scales), **kw)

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
            "settings": [asdict(s) for s in self.settings],
        }

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def n_variants(self) -> int:
        return len(self.settings)

    def variant_info(self, variant: int) -> dict:
        return asdict(self.settings[variant])

    def _on_reset(self, episode_seed: int, variant: int, base_instruction: str | None) -> None:
        self._episode_seed = episode_seed
        self.current = self.settings[variant]
        if (self.current.clamp or self.current.mod_w is not None) and not base_instruction:
            raise ValueError("clamp / mod_w variants need the base instruction at reset")
        self._base_instruction = base_instruction
        self._session_id = str(uuid.uuid4())

    def _seeds(self, chunk_index: int) -> tuple[int, int]:
        match self.noise:
            case NoiseMode.fixed:
                return self.fixed_noise_seed, self.fixed_noise_seed
            case NoiseMode.per_chunk:
                return (derive_seed(self._episode_seed, chunk_index, "video"),
                        derive_seed(self._episode_seed, chunk_index, "action"))

    def _request(self, imgs: dict, o: dict, prompt: str, session_id: str, control: dict | None) -> tuple:
        req = {
            **imgs,
            "observation/joint_position": o["joint_position"],
            "observation/cartesian_position": np.zeros((6,), dtype=np.float64),  # unused by DZ
            "observation/gripper_position": o["gripper_position"],
            "prompt": prompt,
            "session_id": session_id,
        }
        if control is not None:
            req["dz_control"] = {"session_id": session_id, **control}
        resp = self.client.infer(req)
        # instrumented server returns {"actions", "debug"}; stock servers return the bare array
        return (resp["actions"], resp["debug"]) if isinstance(resp, dict) else (resp, {})

    def _query(self, o: dict[str, np.ndarray], instruction: str, chunk_index: int) -> QueryResult:
        t0 = time.perf_counter()
        imgs = {
            "observation/exterior_image_0_left": image_tools.resize_with_pad(o["ext1"], DZ_H, DZ_W),
            "observation/exterior_image_1_left": image_tools.resize_with_pad(o["ext2"], DZ_H, DZ_W),
            "observation/wrist_image_left": image_tools.resize_with_pad(o["wrist"], DZ_H, DZ_W),
        }
        state = {"joint_position": o["joint_position"], "gripper_position": o["gripper_position"]}
        t1 = time.perf_counter()
        if not self.instrumented:
            actions, debug = self._request(imgs, o, instruction, self.session_id, None)
            return QueryResult(np.asarray(actions), imgs, {}, debug,
                               {"prep_s": t1 - t0, "rpc_s": time.perf_counter() - t1}, state)

        s = self.current
        vs, as_ = self._seeds(chunk_index)
        control: dict[str, object] = dict(video_seed=vs, action_seed=as_, record=self.record_activations and chunk_index % self.record_every == 0,
                                          chunk_index=chunk_index, cfg_scale=s.cfg_scale)
        prompt = instruction
        ref_debug = None
        if s.clamp:
            # Two history chains over the same observed frames: the reference continues its own
            # base-prompt history (ref-snap), the executed query its own (snap). One shared snapshot
            # would not work: upstream drops the history when the prompt differs from the one the
            # restored state was built with, so the reference would plan as if at a first chunk.
            snap, ref_snap = f"{self.session_id}-snap", f"{self.session_id}-ref-snap"
            first = chunk_index == 0
            tag = f"{self.session_id}-c{chunk_index}"
            _, ref_debug = self._request(imgs, o, self._base_instruction, f"{self.session_id}-ref",
                                         {**control, **({} if first else {"restore": ref_snap}),
                                          "snapshot": ref_snap, "clamp": "record", "clamp_tag": tag})
            control.update({} if first else {"restore": snap}, clamp="replay", clamp_tag=tag, snapshot=snap)
        elif s.mod_w is not None:
            prompt = self._base_instruction
            control.update(mod_w=s.mod_w, mod_prompt=instruction, mod_target=s.mod_target)
        actions, debug = self._request(imgs, o, prompt, self.session_id, control)
        for d in (debug, ref_debug):
            if d is not None and d.get("history_reset"):
                raise RuntimeError("server dropped a restored session's history (prompt changed): clamp chains are wrong")
        if ref_debug is not None:
            debug = {**debug, "clamp_reference": ref_debug}
        t2 = time.perf_counter()
        # rpc_s minus the server's own total (debug["timing"]["total_s"]) = wire + (de)serialisation
        return QueryResult(np.asarray(actions), imgs, {**control, "prompt": prompt}, debug,
                           {"prep_s": t1 - t0, "rpc_s": t2 - t1}, state)

    def close(self) -> None:
        self.client.close()
