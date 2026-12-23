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
    latency_s: float  # sim obs -> numpy through reply decoded (= sum of client timing parts)
    control: dict[str, Any] = field(default_factory=dict)  # e.g. noise seeds
    debug: dict[str, Any] = field(default_factory=dict)  # server-side debug
    # Client-side breakdown in seconds: obs_s (GPU->CPU copy of sim cameras), plus whatever
    # the policy's _query reports (DreamZero: prep_s = resize, rpc_s = send -> reply).
    timing: dict[str, float] = field(default_factory=dict)
    # Non-image inputs exactly as sent (DreamZero: joint_position, gripper_position)
    request_state: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryResult:
    """What a subclass's ``_query`` returns for one policy call."""

    action_chunk: np.ndarray  # (H, 8): 7 joint positions + gripper
    request_images: dict[str, np.ndarray]  # exactly what was sent, keyed by wire name
    control: dict[str, Any] = field(default_factory=dict)  # what we asked of the server (e.g. seeds)
    debug: dict[str, Any] = field(default_factory=dict)  # what the server reported back
    timing: dict[str, float] = field(default_factory=dict)  # client-side phases, seconds
    request_state: dict[str, np.ndarray] = field(default_factory=dict)  # non-image inputs as sent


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
    def _query(self, o: dict[str, np.ndarray], instruction: str, chunk_index: int) -> QueryResult:
        """Query the server once for a new action chunk."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the server connection."""

    def _on_reset(self, episode_seed: int, variant: int, base_instruction: str | None) -> None:  # noqa: B027
        pass

    @property
    def n_variants(self) -> int:
        """Policy settings to run per episode seed (e.g. guidance strengths), paired on the seed."""
        return 1

    def variant_info(self, variant: int) -> dict:
        """What variant `variant` sets, recorded in each episode's meta.json."""
        return {}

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

    def reset(self, episode_seed: int, variant: int = 0, base_instruction: str | None = None) -> None:
        """`base_instruction`: the scene's unmodified instruction, for variants that also query
        with it (video clamping, modifier-only guidance)."""
        if not 0 <= variant < self.n_variants:
            raise ValueError(f"variant {variant} not in [0, {self.n_variants})")
        self._chunk, self._k, self._chunk_index, self._step = None, 0, -1, 0
        self._on_reset(episode_seed, variant, base_instruction)

    def step(self, obs: dict, instruction: str) -> StepOutput:
        event = None
        if self._chunk is None or self._k >= min(self.open_loop_horizon, len(self._chunk)):
            self._chunk_index += 1
            t0 = time.perf_counter()
            o = sim_obs_to_numpy(obs)
            t1 = time.perf_counter()
            q = self._query(o, instruction, self._chunk_index)
            latency = time.perf_counter() - t0
            chunk = np.asarray(q.action_chunk)
            if chunk.ndim != 2 or chunk.shape[-1] != 8:
                raise ValueError(f"expected an (H, 8) action chunk, got shape {chunk.shape}")
            self._chunk, self._k = chunk, 0
            event = ChunkEvent(self._step, self._chunk_index, instruction, chunk.astype(np.float32),
                               q.request_images, latency, q.control, q.debug,
                               {"obs_s": t1 - t0, **q.timing}, q.request_state)
        a = np.array(self._chunk[self._k], dtype=np.float32)
        if self.binarize_gripper:
            a[-1] = 1.0 if a[-1] > 0.5 else 0.0
        out = StepOutput(a, event, self._k)
        self._k += 1
        self._step += 1
        return out
