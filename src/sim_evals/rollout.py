"""Closed-loop rollout loop. Isaac-dependent: import ONLY after the Isaac Sim app is launched.

Isaac Lab requires ``isaaclab.app.AppLauncher`` to create the Kit runtime before any
``isaaclab`` / ``omni`` / ``pxr`` module is imported (they bind to the running app at import
time). So the entry script launches the app and then imports this module once; everything
Isaac-dependent lives here behind ordinary top-level imports.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import sim_evals.environments  # noqa: F401  (registers the "DROID" gym id)
from sim_evals.policies.base import ChunkedPolicy, sim_obs_to_numpy
from sim_evals.recording import EpisodeMeta, EpisodeRecorder, write_json
from sim_evals.rollout_spec import RolloutSpec
from sim_evals.sim_state import StateNames, capture_state, state_names
from sim_evals.tasks import HOLD_STEPS, SCENES, InstructionSchedule, Layout, SceneId, find_object, placement_check

log = logging.getLogger(__name__)


def make_env(scene: SceneId, device: str) -> gym.Env:
    env_cfg = parse_env_cfg("DROID", device=device, num_envs=1, use_fabric=True)
    env_cfg.set_scene(scene)
    env = gym.make("DROID", cfg=env_cfg)
    env.reset()
    env.reset()  # second render cycle so materials are loaded
    return env


@dataclass(frozen=True)
class EpisodeConfig:
    """Everything that defines one episode besides the env and the policy connection."""

    scene: SceneId
    schedule: InstructionSchedule
    modifier: str | None
    modifier_from_step: int
    seed: int
    variant: int  # policy variant index (ChunkedPolicy.n_variants), e.g. a guidance strength
    max_steps: int
    stop_after_success_steps: int  # negative = always run to max_steps
    video_scale: float
    layout: Layout | None = None  # None = the authored placement (tasks.sample_layout)


def set_layout(env: gym.Env, names: StateNames, scene: SceneId, layout: Layout | None) -> None:
    """Tell the reset event where to put the objects (applied at the next env.reset())."""
    if layout is None:
        env.unwrapped.sim_evals_layout = None
        return
    spec = SCENES[scene]
    objs = names["object_names"]
    env.unwrapped.sim_evals_layout = {
        objs[find_object(objs, spec.source)]: (*layout.source_xy, layout.source_yaw),
        objs[find_object(objs, spec.target)]: (*layout.target_xy, layout.target_yaw),
    }


def run_episode(env: gym.Env, names: StateNames, policy: ChunkedPolicy, cfg: EpisodeConfig, ep_dir: Path,
                episode_index: int = 0) -> EpisodeMeta:
    """Run one episode on an existing env and record it to ep_dir. Returns its meta."""
    scene = SCENES[cfg.scene]
    env_limit = int(env.unwrapped.max_episode_length)
    if not 1 <= cfg.max_steps <= env_limit:
        raise ValueError(f"max_steps={cfg.max_steps} must be in [1, {env_limit}] (the env's time limit)")
    torch.manual_seed(cfg.seed)  # sim-side randomness (gripper observation noise)
    np.random.seed(cfg.seed)
    set_layout(env, names, cfg.scene, cfg.layout)
    obs, _ = env.reset()
    tyaw = cfg.layout.target_yaw if cfg.layout else 0.0
    policy.reset(episode_seed=cfg.seed, variant=cfg.variant, base_instruction=scene.instruction)
    finger_i = find_object(names["joint_names"], "finger_joint")
    rec = EpisodeRecorder(ep_dir, cfg.video_scale)
    t0 = time.time()
    done = False
    n_steps = 0
    first_success = -1
    held = 0  # consecutive steps the placement check has passed
    stop_at = cfg.max_steps
    with torch.no_grad():
        while n_steps < stop_at and not done:
            instr = cfg.schedule.at(n_steps)
            t0s = time.perf_counter()
            state = capture_state(env)  # state *before* executing the action
            placed = placement_check(scene, names["object_names"], state["object_pos"],
                                     float(state["joint_pos"][finger_i]), tyaw).success
            held = held + 1 if placed else 0
            if first_success < 0 and held >= HOLD_STEPS:
                first_success = n_steps - HOLD_STEPS + 1  # the placement started here and held 1 s
                if cfg.stop_after_success_steps >= 0:
                    stop_at = min(cfg.max_steps, n_steps + cfg.stop_after_success_steps)
            cams = sim_obs_to_numpy(obs)
            t1s = time.perf_counter()
            out = policy.step(obs, instr)  # includes the server round trip on query steps
            t2s = time.perf_counter()
            obs, _, term, trunc, _ = env.step(torch.as_tensor(out.action)[None])
            t3s = time.perf_counter()
            if out.chunk is not None:
                rec.add_chunk(out.chunk)
            rec.add_step(action=out.action, chunk_index=policy.chunk_index, step_in_chunk=out.step_in_chunk,
                         instruction=instr, state=state, cams=cams,
                         timing={"capture_s": t1s - t0s, "policy_s": t2s - t1s, "env_s": t3s - t2s})
            done = bool(term) or bool(trunc)
            n_steps += 1
        # Isaac Lab auto-resets on term/trunc, so only re-read state if the episode didn't end.
        final = state if done else capture_state(env)
    success = placement_check(scene, names["object_names"], final["object_pos"],
                              float(final["joint_pos"][finger_i]), tyaw)
    meta = EpisodeMeta(
        episode=episode_index, seed=cfg.seed, scene=cfg.scene, names=names, schedule=cfg.schedule.segments,
        modifier=cfg.modifier, modifier_from_step=cfg.modifier_from_step, session_id=policy.session_id,
        n_steps=n_steps, wall_time_s=time.time() - t0, success=success,
        variant=policy.variant_info(cfg.variant), first_success_step=first_success,
        layout=dataclasses.asdict(cfg.layout) if cfg.layout else None,
    )
    rec.finalize(meta)
    phases = {k[2:]: float(np.sum(v)) for k, v in rec.steps.items() if k.startswith("t_")}
    log.info("ep %d (seed %d, %s) done: %d steps, %.0fs, success=%s (first at step %d) | time by phase (s): %s",
             episode_index, cfg.seed, meta.variant, n_steps, meta.wall_time_s, success.success, first_success,
             {k: round(v, 1) for k, v in phases.items()})
    return meta


def run(spec: RolloutSpec, policy: ChunkedPolicy, run_dir: Path, run_meta: dict[str, Any]) -> None:
    """Run spec.episodes seeds x policy variants in one scene, recording to run_dir/episodes/ep_NNNN."""
    env = make_env(spec.scene, spec.device)
    names = state_names(env)
    write_json(run_dir / "run.json", {**run_meta, "names": names,
                                      "env_max_steps": int(env.unwrapped.max_episode_length)})
    log.info("writing to %s", run_dir)
    n_var = policy.n_variants  # each seed runs once per policy variant (paired on the seed)
    for ep in range(spec.episodes * n_var):
        cfg = EpisodeConfig(spec.scene, spec.schedule, spec.modifier, spec.modifier_from_step,
                            spec.base_seed + ep // n_var, ep % n_var, spec.max_steps,
                            spec.stop_after_success_steps, spec.video_scale)
        run_episode(env, names, policy, cfg, run_dir / "episodes" / f"ep_{ep:04d}", ep)
    env.close()
