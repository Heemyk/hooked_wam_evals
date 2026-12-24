"""Open-loop mechanism screen for E1-E3 at recorded states (no simulator needed).

Each (state, seed, condition) is one query in a FRESH session at a recorded observation:
the regime right after a prompt change, where upstream DreamZero drops its frame history
anyway. All conditions at a (state, seed) share the same noise seeds, so differences between
conditions are paired; the spread across seeds within a condition is the baseline.

Conditions (base = the scene instruction):
  E1  base at guidance strength 1, 3, 5, 7
  E2  alternative instruction, free vs video clamped to the base plan (same state and seed)
  E3  base + "slowly" at strength 5, at strength 1, and clamped to the base plan
Every query also logs the conditional vs negative action velocity gap (E2, second part).

  python scripts/screen_open_loop.py --episode runs/bench-2xh100/<run>/episodes/ep_0000 \\
      --host <tunnel host> --port <tunnel port>

Writes <out>/results.jsonl + <out>/actions.npz, appending as it goes; rerunning resumes.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tyro
from openpi_client import image_tools

from sim_evals.policies.dreamzero import DZ_H, DZ_W, derive_seed
from sim_evals.policies.ws_protocol import RoboArenaWsClient
from sim_evals.tasks import SCENES, compose_instruction

log = logging.getLogger("screen")
GRIPPER_SCALE = np.pi / 4  # env's gripper_pos = finger_joint / (pi/4), clipped to [0, 1]


@dataclass(frozen=True)
class Condition:
    name: str
    prompt: str
    cfg_scale: float
    clamp: str = "none"  # none | record | replay (replay uses the base_w5 query's video plan)


# Exact strength 1 needs a server with the _get_caches fix (2026-12-22); older boots assert
# cfg != 1 with 2 ranks, and the assert kills the rank group (server must be restarted).
STRENGTH_ONE = 1.0


def conditions(base: str, alt: str, slow_modifier: str) -> list[Condition]:
    slow = compose_instruction(base, slow_modifier)
    return [  # base_w5 first: it records the video plan the clamped conditions replay
        Condition("base_w5", base, 5.0, "record"),
        Condition("base_w1", base, STRENGTH_ONE),
        Condition("base_w3", base, 3.0),
        Condition("base_w7", base, 7.0),
        Condition("alt_w5", alt, 5.0),
        Condition("alt_w5_clamped", alt, 5.0, "replay"),
        Condition("slow_w5", slow, 5.0),
        Condition("slow_w1", slow, STRENGTH_ONE),
        Condition("slow_w5_clamped", slow, 5.0, "replay"),
    ]


@dataclass
class Config:
    episode: Path  # a recorded episode dir (chunks.npz + steps.npz + meta.json)
    host: str
    port: int
    out: Path = Path("runs/screen")
    # chunk indices to use as states; defaults span approach, grasp, lift, carry, release in scene 1
    chunks: tuple[int, ...] = (0, 6, 11, 13, 16, 20)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    alt_instruction: str = "move the bowl to the left"  # E2: different goal, same scene
    slow_modifier: str = "slower"  # E3: key of tasks.MODIFIERS
    record_activations: bool = True  # pooled activations for later probing (E5)


def recorded_state(ep: Path, chunk: int) -> tuple[int, dict[str, np.ndarray]]:
    """Exact policy inputs at a recorded query: images as sent, joint and gripper state."""
    c = np.load(ep / "chunks.npz")
    meta = json.loads((ep / "meta.json").read_text())
    step = int(c["step"][chunk])
    obs = {f"observation/{k}": c[f"img/{k}"][chunk]
           for k in ("exterior_image_0_left", "exterior_image_1_left", "wrist_image_left")}
    if "state/joint_position" in c.files:  # recorded since 2026-12-22
        obs["observation/joint_position"] = c["state/joint_position"][chunk]
        obs["observation/gripper_position"] = c["state/gripper_position"][chunk]
    else:  # older episodes: rebuild from sim state (without the env's gripper observation noise)
        s = np.load(ep / "steps.npz")
        names = meta["names"]["joint_names"]
        q = s["joint_pos"][step]
        obs["observation/joint_position"] = q[:7].astype(np.float64)
        g = q[names.index("finger_joint")] / GRIPPER_SCALE
        obs["observation/gripper_position"] = np.clip(np.array([g], np.float64), 0.0, 1.0)
    for k in ("exterior_image_0_left", "exterior_image_1_left", "wrist_image_left"):
        img = obs[f"observation/{k}"]
        if img.shape[:2] != (DZ_H, DZ_W):
            obs[f"observation/{k}"] = image_tools.resize_with_pad(img, DZ_H, DZ_W)
    obs["observation/cartesian_position"] = np.zeros(6, np.float64)  # unused by DreamZero
    return step, obs


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO)
    meta = json.loads((cfg.episode / "meta.json").read_text())
    base = SCENES[meta["scene"]].instruction
    conds = conditions(base, cfg.alt_instruction, cfg.slow_modifier)
    cfg.out.mkdir(parents=True, exist_ok=True)
    res_path, act_path = cfg.out / "results.jsonl", cfg.out / "actions.npz"
    done = {json.loads(line)["key"] for line in res_path.open()} if res_path.exists() else set()
    actions = dict(np.load(act_path)) if act_path.exists() else {}
    (cfg.out / "screen_config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in asdict(cfg).items()}, "conditions": [asdict(c) for c in conds]}, indent=2))

    client = RoboArenaWsClient(cfg.host, cfg.port)
    n_total = len(cfg.chunks) * len(cfg.seeds) * len(conds)
    t_start = time.time()
    with res_path.open("a") as res:
        for chunk in cfg.chunks:
            step, obs = recorded_state(cfg.episode, chunk)
            for seed in cfg.seeds:
                # same noise for every condition at this (state, seed): differences are paired
                vs, as_ = derive_seed(seed, chunk, "video"), derive_seed(seed, chunk, "action")
                tag = f"{cfg.episode}:{chunk}:{seed}"
                for c in conds:
                    key = f"c{chunk}-s{seed}-{c.name}"
                    if key in done:
                        continue
                    if c.clamp == "replay" and f"c{chunk}-s{seed}-base_w5" not in done:
                        raise RuntimeError(f"{key} needs base_w5 recorded in this run first")
                    ctl = {"video_seed": vs, "action_seed": as_, "cfg_scale": c.cfg_scale,
                           "record": cfg.record_activations, "chunk_index": 0}
                    if c.clamp != "none":
                        ctl |= {"clamp": c.clamp, "clamp_tag": tag}
                    t0 = time.perf_counter()
                    r = client.infer({**obs, "prompt": c.prompt, "session_id": f"screen-{key}",
                                      "dz_control": ctl})
                    dt = time.perf_counter() - t0
                    actions[key] = np.asarray(r["actions"], np.float32)
                    d = r["debug"]
                    row = {"key": key, "chunk": chunk, "step": step, "seed": seed, "condition": c.name,
                           "prompt": c.prompt, "cfg_scale": c.cfg_scale, "clamp": c.clamp,
                           "rpc_s": dt, "server": {k: d[k] for k in (
                               "cfg_scale", "clamp", "clamp_misses", "action_cond_neg_gap", "dit_steps_run",
                               "record_path", "serving")}}
                    res.write(json.dumps(row) + "\n")
                    res.flush()
                    done.add(key)
                    log.info("%d/%d %s %.1fs gap=%.3f misses=%d", len(done), n_total, key, dt,
                             d["action_cond_neg_gap"] or float("nan"), d["clamp_misses"])
                np.savez(act_path, **actions)  # checkpoint after each (state, seed) block
    client.close()
    log.info("screen done: %d queries in %.0fs", len(done), time.time() - t_start)


if __name__ == "__main__":
    main(tyro.cli(Config))
