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

import json
import subprocess
from pathlib import Path
from typing import Any

import mediapy
import numpy as np

from .policies.base import ChunkEvent


def _jsonable(x: Any) -> Any:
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
    path.write_text(json.dumps(_jsonable(obj), indent=2))


def git_info(repo: Path) -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=repo, text=True).strip()
        except Exception:
            return None
    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


class EpisodeRecorder:
    def __init__(self, ep_dir: Path, video_scale: float = 0.5):
        self.dir = ep_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.video_scale = video_scale
        self.steps: dict[str, list] = {}
        self.chunks: list[ChunkEvent] = []
        self.frames: dict[str, list[np.ndarray]] = {"ext1": [], "ext2": [], "wrist": []}
        self._instr: dict[str, int] = {}

    def _frame(self, img: np.ndarray) -> np.ndarray:
        if self.video_scale == 1.0:
            return img
        h, w = img.shape[:2]
        return mediapy.resize_image(img, (int(h * self.video_scale), int(w * self.video_scale)))

    def add_step(self, *, action, chunk_index, step_in_chunk, instruction, state, cams):
        iid = self._instr.setdefault(instruction, len(self._instr))
        row = {"action": action, "chunk_index": chunk_index, "step_in_chunk": step_in_chunk,
               "instruction_id": iid, **state}
        for k, v in row.items():
            self.steps.setdefault(k, []).append(np.asarray(v))
        for k in self.frames:
            self.frames[k].append(self._frame(cams[k]))

    def add_chunk(self, ev: ChunkEvent) -> None:
        self.chunks.append(ev)

    def finalize(self, meta: dict, fps: int = 15) -> None:
        np.savez_compressed(self.dir / "steps.npz", **{k: np.stack(v) for k, v in self.steps.items()})
        if self.chunks:
            img_keys = list(self.chunks[0].request_images)
            arrays = {
                "step": np.array([c.step for c in self.chunks]),
                "chunk_index": np.array([c.chunk_index for c in self.chunks]),
                "action_chunk": np.stack([c.action_chunk for c in self.chunks]),
                "latency_s": np.array([c.latency_s for c in self.chunks]),
                "video_seed": np.array([c.control.get("video_seed", -1) for c in self.chunks]),
                "action_seed": np.array([c.control.get("action_seed", -1) for c in self.chunks]),
            }
            for k in img_keys:
                arrays["img/" + k.split("/")[-1]] = np.stack([c.request_images[k] for c in self.chunks])
            np.savez_compressed(self.dir / "chunks.npz", **arrays)
            with open(self.dir / "chunks.jsonl", "w") as f:
                for c in self.chunks:
                    f.write(json.dumps(_jsonable({"chunk_index": c.chunk_index, "step": c.step,
                                                  "instruction": c.instruction, "control": c.control,
                                                  "debug": c.debug, "latency_s": c.latency_s})) + "\n")
        meta["instructions"] = {v: k for k, v in self._instr.items()}
        write_json(self.dir / "meta.json", meta)
        for k, fr in self.frames.items():  # last: a video failure must not lose the data above
            if not fr:
                continue
            try:
                mediapy.write_video(self.dir / f"cam_{k}.mp4", fr, fps=fps)
            except Exception as e:  # e.g. ffmpeg missing
                np.savez_compressed(self.dir / f"cam_{k}.npz", frames=np.stack(fr))
                print(f"video write failed ({e}); saved raw frames to cam_{k}.npz")
