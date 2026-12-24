"""One sweep worker: run this task's pending cells (one scene) against a policy server.

Launched by infra/kempner/jobs/sweep.sbatch (one per array task) after its DreamZero server is
up, but runs anywhere Isaac Sim does:

  python scripts/sweep_worker.py --spec sweeps/e1_strength.toml --sweep-dir runs/e1 \\
      --n-tasks 8 --task 0 --host localhost --port 8000

Without --scene it orchestrates: one Isaac subprocess per scene in this task's share (Isaac Lab
can't rebuild a different scene in one process). Resumable: cells with a meta.json are skipped;
an interrupted cell is rerun from scratch.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import tyro

from sim_evals.isaac_app import isaac_app
from sim_evals.features import write_features
from sim_evals.policies.dreamzero import DreamZeroClient, DZSettings, NoiseMode
from sim_evals.recording import git_info, write_json
from sim_evals.sweep import NO_MODIFIER, SweepSpec, cell_dir, is_done, shard, write_spec
from sim_evals.tasks import SCENES, InstructionSchedule, sample_layout

REPO = Path(__file__).resolve().parents[1]
log = logging.getLogger("sweep_worker")


@dataclass
class Config:
    spec: Path
    sweep_dir: Path
    n_tasks: int
    task: int
    host: str = "localhost"
    port: int = 8000
    record_activations: bool = True
    noise: NoiseMode = NoiseMode.per_chunk
    device: str = "cuda:0"
    headless: bool = True
    scene: int = 0  # 0 = orchestrate every scene of this task's share, each in its own process


def code_version() -> dict:
    """Git state of the checkout, or of the laptop checkout it was synced from (kctl.sh sync)."""
    info = git_info(REPO)
    synced = REPO / ".sync_info.json"
    if info.get("sha") is None and synced.exists():
        info = {**json.loads(synced.read_text()), "source": "kctl.sh sync"}
    return info


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = SweepSpec.load(cfg.spec)
    cells = shard(spec, cfg.n_tasks, cfg.task)
    if cfg.scene == 0:
        write_spec(spec, cfg.sweep_dir)
        todo = [c for c in cells if not is_done(cfg.sweep_dir, c)]
        scenes = sorted({c.scene for c in todo})
        log.info("task %d/%d: %d cells, %d to do, scenes %s", cfg.task, cfg.n_tasks, len(cells), len(todo), scenes)
        failed = [sc for sc in scenes
                  if subprocess.run([sys.executable, __file__, *sys.argv[1:], "--scene", str(sc)]).returncode]
        if failed:
            raise SystemExit(f"scene process(es) failed: {failed}")
        return
    run_scene(cfg, spec, [c for c in cells if c.scene == cfg.scene and not is_done(cfg.sweep_dir, c)])


def run_scene(cfg: Config, spec: SweepSpec, todo: list) -> None:
    if not todo:
        return
    scene = todo[0].scene

    with isaac_app(cfg.headless, cfg.device):
        from sim_evals.rollout import EpisodeConfig, make_env, run_episode  # needs the running app
        from sim_evals.sim_state import state_names

        env = make_env(scene, cfg.device)
        names = state_names(env)
        conds = sorted({c.condition for c in todo}, key=lambda c: c.key)
        policy = DreamZeroClient(cfg.host, cfg.port, record_activations=cfg.record_activations,
                                 record_every=spec.record_every, noise=cfg.noise,
                                 settings=tuple(DZSettings(**c.settings()) for c in conds))
        job = os.environ.get("SLURM_JOB_ID", "local")
        write_json(cfg.sweep_dir / "workers" / f"task{cfg.task:03d}-s{scene}-{job}.json", {
            "config": asdict(cfg), "spec": spec.to_json(), "scene": scene, "cells": [c.key for c in todo],
            "git": code_version(), "policy": policy.metadata, "names": names, "host": socket.gethostname(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        base = SCENES[scene].instruction
        try:
            for i, cell in enumerate(todo):
                modifier = None if cell.condition.modifier == NO_MODIFIER else cell.condition.modifier
                ep = EpisodeConfig(
                    scene=scene,
                    schedule=InstructionSchedule.build(base, modifier, spec.modifier_from_step,
                                                       spec.modifier_template),
                    modifier=modifier, modifier_from_step=spec.modifier_from_step, seed=cell.seed,
                    variant=conds.index(cell.condition), max_steps=spec.max_steps,
                    stop_after_success_steps=spec.stop_after_success_steps, video_scale=spec.video_scale,
                    layout=sample_layout(scene, cell.layout))
                final = cell_dir(cfg.sweep_dir, cell)
                tmp = final.with_name(f"{final.name}.partial-{job}")
                shutil.rmtree(tmp, ignore_errors=True)
                meta = run_episode(env, names, policy, ep, tmp, i)
                write_json(tmp / "cell.json", {**asdict(cell), "key": cell.key, "task": cfg.task, "job": job})
                try:  # numbers for the dashboard; a failure here mustn't lose the episode
                    write_features(tmp)
                except Exception:
                    log.exception("features failed for %s (recompute with scripts/aggregate_sweep.py)", cell.key)
                shutil.rmtree(final, ignore_errors=True)  # a leftover without meta.json
                tmp.rename(final)
                log.info("cell %s done (%d/%d): success=%s", cell.key, i + 1, len(todo), meta.success.success)
        finally:
            policy.close()
            env.close()


if __name__ == "__main__":
    main(tyro.cli(Config))
