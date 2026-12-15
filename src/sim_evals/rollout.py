"""Closed-loop rollout loop. Isaac-dependent: import ONLY after the Isaac Sim app is launched.

Isaac Lab requires ``isaaclab.app.AppLauncher`` to create the Kit runtime before any
``isaaclab`` / ``omni`` / ``pxr`` module is imported (they bind to the running app at import
time). So the entry script launches the app and then imports this module once; everything
Isaac-dependent lives here behind ordinary top-level imports.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import sim_evals.environments  # noqa: F401  (registers the "DROID" gym id)
from sim_evals.policies.base import ChunkedPolicy, sim_obs_to_numpy
from sim_evals.recording import EpisodeRecorder, write_json
from sim_evals.sim_state import capture_state, state_names
from sim_evals.tasks import SCENES, InstructionSchedule, success_heuristic

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RolloutSpec:
    scene: int
    schedule: InstructionSchedule
    modifier: str | None
    modifier_from_step: int
    episodes: int
    base_seed: int
    max_steps: int
    video_scale: float
    device: str


def make_env(scene: int, device: str) -> gym.Env:
    env_cfg = parse_env_cfg("DROID", device=device, num_envs=1, use_fabric=True)
    env_cfg.set_scene(scene)
    env = gym.make("DROID", cfg=env_cfg)
    env.reset()
    env.reset()  # second render cycle so materials are loaded
    return env


def run(spec: RolloutSpec, policy: ChunkedPolicy, run_dir: Path, run_meta: dict) -> None:
    scene = SCENES[spec.scene]
    env = make_env(spec.scene, spec.device)
    names = state_names(env)
    env_limit = int(env.unwrapped.max_episode_length)
    if spec.max_steps > env_limit:
        raise ValueError(f"max_steps={spec.max_steps} exceeds the env's time limit ({env_limit} steps)")

    write_json(run_dir / "run.json", {**run_meta, "names": names, "env_max_steps": env_limit})
    log.info("writing to %s", run_dir)

    with torch.no_grad():
        for ep in range(spec.episodes):
            seed = spec.base_seed + ep
            torch.manual_seed(seed)  # sim-side randomness (gripper observation noise)
            np.random.seed(seed)
            obs, _ = env.reset()
            policy.reset(episode_seed=seed)
            rec = EpisodeRecorder(run_dir / "episodes" / f"ep_{ep:04d}", spec.video_scale)
            t0 = time.time()
            state = capture_state(env)
            done = False
            n_steps = 0
            while n_steps < spec.max_steps and not done:
                instr = spec.schedule.at(n_steps)
                state = capture_state(env)  # state *before* executing the action
                out = policy.step(obs, instr)
                if out.chunk is not None:
                    rec.add_chunk(out.chunk)
                rec.add_step(action=out.action, chunk_index=policy.chunk_index,
                             step_in_chunk=out.step_in_chunk, instruction=instr, state=state,
                             cams=sim_obs_to_numpy(obs))
                obs, _, term, trunc, _ = env.step(torch.as_tensor(out.action)[None])
                done = bool(term) or bool(trunc)
                n_steps += 1
            # Isaac Lab auto-resets on term/trunc, so only re-read state if the episode didn't end.
            final = state if done else capture_state(env)
            success = success_heuristic(scene, names["object_names"], final["object_pos"])
            rec.finalize({
                "episode": ep, "seed": seed, "scene": spec.scene, "names": names,
                "schedule": spec.schedule.segments, "modifier": spec.modifier,
                "modifier_from_step": spec.modifier_from_step, "session_id": policy.session_id,
                "n_steps": n_steps, "wall_time_s": time.time() - t0, "success": success,
            })
            log.info("ep %d done: %d steps, %.0fs, success=%s", ep, n_steps, time.time() - t0,
                     success.get("success"))
    env.close()
