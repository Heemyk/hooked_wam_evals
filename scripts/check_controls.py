"""Exactness checks for the research controls, with identical inputs (no simulator).

Replays a recorded episode's policy inputs chunk by chunk through DreamZeroClient, so sessions
carry history exactly as in closed loop, under several settings that must all reproduce the plain
run bit for bit:
  plain again          the server is deterministic across sessions
  clamp, no modifier   clamping to the plan of the same prompt changes nothing; exercises session
                       snapshot/restore and latent record/replay on every chunk
  E4 w=0, no modifier  the third branch with weight 0 adds nothing (and its caches track history)
  E4 w=0, lift_high    same, with a different third-branch prompt
Closed-loop episodes can't test this: the renderer gives slightly different pixels on every reset.

Launched like a sweep worker (infra/kempner/jobs/sweep.sbatch, kind = "check"); writes
<sweep-dir>/check.json and prints PASS/FAIL per setting.
"""

from __future__ import annotations

import json
import logging
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tyro

from sim_evals.policies.dreamzero import DreamZeroClient, DZSettings
from sim_evals.tasks import SCENES, compose_instruction

log = logging.getLogger("check")


@dataclass
class Config:
    spec: Path  # TOML: name, kind = "check", episode (cell dir relative to the runs root), n_chunks
    sweep_dir: Path
    n_tasks: int = 1
    task: int = 0
    host: str = "localhost"
    port: int = 8000


def recorded_inputs(ep: Path, n: int) -> list[dict[str, np.ndarray]]:
    c = np.load(ep / "chunks.npz")
    return [{"ext1": c["img/exterior_image_0_left"][i], "ext2": c["img/exterior_image_1_left"][i],
             "wrist": c["img/wrist_image_left"][i], "joint_position": c["state/joint_position"][i],
             "gripper_position": c["state/gripper_position"][i]} for i in range(min(n, len(c["step"])))]


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = tomllib.loads(cfg.spec.read_text())
    if cfg.task != 0:
        return  # one task does the whole check
    ep = cfg.sweep_dir.parent / spec["episode"]
    base = SCENES[json.loads((ep / "meta.json").read_text())["scene"]].instruction
    inputs = recorded_inputs(ep, int(spec.get("n_chunks", 8)))
    runs = [("plain", DZSettings(), base), ("plain again", DZSettings(), base),
            ("clamp, no modifier", DZSettings(clamp=True), base),
            ("E4 w=0, no modifier", DZSettings(mod_w=0.0), base),
            ("E4 w=0, lift_high", DZSettings(mod_w=0.0), compose_instruction(base, "lift_high"))]
    client = DreamZeroClient(cfg.host, cfg.port, record_activations=False, settings=tuple(s for _, s, _ in runs))
    out = {}
    for v, (name, settings, instruction) in enumerate(runs):
        client.reset(episode_seed=0, variant=v, base_instruction=base)
        out[name] = np.stack([np.asarray(client._query(o, instruction, k).action_chunk)
                              for k, o in enumerate(inputs)])
    client.close()
    ref = out["plain"]
    report = {"episode": str(ep), "n_chunks": len(inputs), "results": {}}
    for name, a in out.items():
        diff = np.abs(a - ref)
        first = next((k for k in range(len(a)) if diff[k].max() > 0), None)
        report["results"][name] = {"exact": bool(diff.max() == 0), "max_abs_diff": float(diff.max()),
                                   "first_differing_chunk": first}
        log.info("%-22s %s  max|da|=%.3g  first differing chunk=%s", name,
                 "PASS" if diff.max() == 0 else "FAIL", diff.max(), first)
    (cfg.sweep_dir).mkdir(parents=True, exist_ok=True)
    (cfg.sweep_dir / "check.json").write_text(json.dumps({**report, "settings": [asdict(s) for _, s, _ in runs]},
                                                         indent=2))
    failed = [n for n, r in report["results"].items() if not r["exact"]]
    if failed:
        raise SystemExit(f"FAILED exactness: {failed}")  # nonzero exit: dependent jobs don't start


if __name__ == "__main__":
    main(tyro.cli(Config))
