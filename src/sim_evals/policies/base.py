"""Chunked remote-policy base class.

A policy is queried once per chunk; ``open_loop_horizon`` actions of each
returned chunk are executed before re-querying. Every query is surfaced as a
``ChunkEvent`` so the recorder can log exactly what the model saw and returned.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def sim_obs_to_numpy(obs: dict) -> dict[str, np.ndarray]:
    """Isaac Lab DROID env observation -> plain numpy (env 0)."""
    p = obs["policy"]
    return {
        "ext1": p["external_cam"][0].detach().cpu().numpy(),  # "right" camera
        "ext2": p["external_cam_2"][0].detach().cpu().numpy(),  # "left" camera
        "wrist": p["wrist_cam"][0].detach().cpu().numpy(),
        "joint_position": p["arm_joint_pos"].detach().cpu().numpy().astype(np.float64),
        "gripper_position": p["gripper_pos"].detach().cpu().numpy().astype(np.float64),
    }


@dataclass
class ChunkEvent:
    step: int  # env step at which the chunk was requested
    chunk_index: int
    instruction: str
    action_chunk: np.ndarray  # (H, 8) as returned by the server
    request_images: dict[str, np.ndarray]  # exactly what was sent
    latency_s: float
    control: dict[str, Any] = field(default_factory=dict)  # e.g. noise seeds
    debug: dict[str, Any] = field(default_factory=dict)  # server-side debug


@dataclass
class StepOutput:
    action: np.ndarray  # (8,) executed action (gripper binarised)
    chunk: ChunkEvent | None  # set on steps where the server was queried
    step_in_chunk: int


class ChunkedPolicy(abc.ABC):
    def __init__(self, open_loop_horizon: int = 8, binarize_gripper: bool = True):
        self.open_loop_horizon = open_loop_horizon
        self.binarize_gripper = binarize_gripper
        self._chunk: np.ndarray | None = None
        self._k = 0
        self._chunk_index = -1
        self._step = 0

    # --- subclass API -----------------------------------------------------
    @abc.abstractmethod
    def _query(self, o: dict[str, np.ndarray], instruction: str, chunk_index: int
               ) -> tuple[np.ndarray, dict[str, np.ndarray], dict, dict]:
        """Return (action_chunk, request_images, control, debug)."""

    def _on_reset(self, episode_seed: int) -> None:  # noqa: B027
        pass

    @property
    def metadata(self) -> dict:
        return {}

    @property
    def session_id(self) -> str | None:
        """Server-side session id for this episode; None for stateless policies."""
        return None

    # --- public -----------------------------------------------------------
    @property
    def chunk_index(self) -> int:
        return self._chunk_index

    def reset(self, episode_seed: int = 0) -> None:
        self._chunk, self._k, self._chunk_index, self._step = None, 0, -1, 0
        self._on_reset(episode_seed)

    def step(self, obs: dict, instruction: str) -> StepOutput:
        event = None
        if self._chunk is None or self._k >= min(self.open_loop_horizon, len(self._chunk)):
            self._chunk_index += 1
            o = sim_obs_to_numpy(obs)
            t0 = time.perf_counter()
            chunk, imgs, control, debug = self._query(o, instruction, self._chunk_index)
            latency = time.perf_counter() - t0
            chunk = np.asarray(chunk)
            assert chunk.ndim == 2 and chunk.shape[-1] == 8, chunk.shape
            self._chunk, self._k = chunk, 0
            event = ChunkEvent(self._step, self._chunk_index, instruction, chunk.astype(np.float32),
                               imgs, latency, control, debug)
        a = np.array(self._chunk[self._k], dtype=np.float32)
        if self.binarize_gripper:
            a[-1] = 1.0 if a[-1] > 0.5 else 0.0
        out = StepOutput(a, event, self._k)
        self._k += 1
        self._step += 1
        return out
