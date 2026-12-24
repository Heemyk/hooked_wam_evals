"""On-disk episode format (client side).

runs/<exp>/<run_id>/
  run.json                      config, git sha, policy + server metadata
  episodes/ep_XXXX/
    meta.json                   seeds, session_id, instruction schedule, success, names
    steps.npz                   per env step (15 Hz): action, chunk_index, step_in_chunk,
                                instruction_id, joint_pos/vel, body_pos/quat, object_pos/quat
    chunks.npz                  per policy query: step, action_chunk, latency, noise seeds,
                                exact policy input images (uint8)
    chunks.jsonl                per query: instruction, control, server debug (incl. path of
                                server-side activation record)
    cam_{ext1,ext2,wrist}.mp4   raw sim camera feeds

Server-side activation / noise / imagined-latent records live on the policy
machine under <server_log_root>/<session_id>/chunk_XXXX.npz and are joined on
(session_id, chunk_index).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mediapy
import numpy as np

from .policies.base import ChunkEvent
from .tasks import SceneId, SuccessCheck

if TYPE_CHECKING:  # annotations only; keeps this module importable without torch (laptop analysis)
    from .sim_state import SimState, StateNames

log = logging.getLogger(__name__)
CAMERAS = ("ext1", "ext2", "wrist")


@dataclass(frozen=True)
class EpisodeMeta:
    """Contents of meta.json (plus the ``instructions`` id->text map the recorder adds)."""

    episode: int
    seed: int
    scene: SceneId
    names: StateNames
    schedule: tuple[tuple[int, str], ...]
    modifier: str | None  # None = unmodified base instruction
    modifier_from_step: int
    session_id: str | None  # None for stateless policies
    n_steps: int
    wall_time_s: float
    success: SuccessCheck
    variant: dict  # policy settings for this episode (ChunkedPolicy.variant_info), {} if none
    # first step of the first placement that held HOLD_STEPS (1 s) on the pre-action state; -1 = never
    first_success_step: int
    layout: dict | None = None  # tasks.Layout fields; None = the authored placement


def _jsonable(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"<array {x.shape} {x.dtype}>"
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2))


def git_info(repo: Path) -> dict[str, str | bool | None]:
    """Commit and dirty flag of ``repo``; sha is None when it isn't a git checkout
    (the sim box gets the code by rsync, without .git)."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"sha": None, "dirty": None}
    return {"sha": sha, "dirty": dirty}


class EpisodeRecorder:
    def __init__(self, ep_dir: Path, video_scale: float = 0.5) -> None:
        self.dir = ep_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.video_scale = video_scale
        self.steps: dict[str, list[np.ndarray]] = {}
        self.chunks: list[ChunkEvent] = []
        self.frames: dict[str, list[np.ndarray]] = {k: [] for k in CAMERAS}
        self._instr: dict[str, int] = {}

    def _frame(self, img: np.ndarray) -> np.ndarray:
        if self.video_scale == 1.0:
            return img
        h, w = img.shape[:2]
        return mediapy.resize_image(img, (int(h * self.video_scale), int(w * self.video_scale)))

    def add_step(self, *, action: np.ndarray, chunk_index: int, step_in_chunk: int, instruction: str,
                 state: SimState, cams: dict[str, np.ndarray], timing: dict[str, float]) -> None:
        """``timing``: this step's wall-clock phases in seconds, stored as ``t_<name>`` columns,
        plus ``t_record_s`` (this method's own cost, mostly video-frame resizing)."""
        t0 = time.perf_counter()
        iid = self._instr.setdefault(instruction, len(self._instr))
        row = {"action": action, "chunk_index": chunk_index, "step_in_chunk": step_in_chunk,
               "instruction_id": iid, **state, **{f"t_{k}": v for k, v in timing.items()}}
        for k, v in row.items():
            self.steps.setdefault(k, []).append(np.asarray(v))
        for k in self.frames:
            self.frames[k].append(self._frame(cams[k]))
        self.steps.setdefault("t_record_s", []).append(np.asarray(time.perf_counter() - t0))

    def add_chunk(self, ev: ChunkEvent) -> None:
        self.chunks.append(ev)

    def finalize(self, meta: EpisodeMeta, fps: int = 15) -> None:
        np.savez_compressed(self.dir / "steps.npz", **{k: np.stack(v) for k, v in self.steps.items()})
        if self.chunks:
            img_keys = list(self.chunks[0].request_images)
            arrays = {
                "step": np.array([c.step for c in self.chunks]),
                "chunk_index": np.array([c.chunk_index for c in self.chunks]),
                "action_chunk": np.stack([c.action_chunk for c in self.chunks]),
                "latency_s": np.array([c.latency_s for c in self.chunks]),
            }
            for k in self.chunks[0].request_state:  # non-image policy inputs, as state/<name>
                arrays[f"state/{k}"] = np.stack([c.request_state[k] for c in self.chunks])
            for k in self.chunks[0].timing:  # client-side phases, as timing_<name>
                arrays[f"timing_{k}"] = np.array([c.timing[k] for c in self.chunks])
            for seed_key in ("video_seed", "action_seed"):  # only policies that set seeds (instrumented DZ)
                if all(seed_key in c.control for c in self.chunks):
                    arrays[seed_key] = np.array([c.control[seed_key] for c in self.chunks], np.int64)
            for k in img_keys:
                arrays["img/" + k.split("/")[-1]] = np.stack([c.request_images[k] for c in self.chunks])
            np.savez_compressed(self.dir / "chunks.npz", **arrays)
            with open(self.dir / "chunks.jsonl", "w") as f:
                for c in self.chunks:
                    f.write(json.dumps(_jsonable({"chunk_index": c.chunk_index, "step": c.step,
                                                  "instruction": c.instruction, "control": c.control,
                                                  "debug": c.debug, "latency_s": c.latency_s,
                                                  "timing": c.timing})) + "\n")
        write_json(self.dir / "meta.json",
                   {**_jsonable(meta), "instructions": {v: k for k, v in self._instr.items()}})
        for k, fr in self.frames.items():  # last: a video failure must not lose the data above
            if not fr:
                continue
            try:
                mediapy.write_video(self.dir / f"cam_{k}.mp4", fr, fps=fps)
            except RuntimeError as e:  # mediapy raises RuntimeError when ffmpeg is missing or fails
                np.savez_compressed(self.dir / f"cam_{k}.npz", frames=np.stack(fr))
                log.warning("video write failed (%s); saved raw frames to cam_%s.npz", e, k)
