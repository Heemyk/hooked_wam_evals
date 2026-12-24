"""E6 (flow reversal round trips) and B1 (video vs action noise) at recorded states, open loop.

Same states as the X6 screen (4 phases of each validation episode), each query a fresh session
(so every pass starts from the identical state). Per (state, seed), at each guidance strength:

  P        production sampler from seeded noise (the real policy's chunk); stored
  P2       production, another seed (seed-to-seed spread)
  for each step count n:
    E{n}   Euler (model at every step) from the same noise; stored   -> Euler vs production
    I{n}   Euler inverse from E{n}'s final latents -> recovered noise; stored
    R{n}   Euler forward from I{n}                                    -> Euler round trip
    IP{n}  Euler inverse from P's final latents (invert the real policy's chunk)
    RP{n}  production forward from IP{n}                              -> round trip under the real policy
  B1 (strength 5 only): production with the video seed varied and the action seed fixed (3), and
  the reverse (3).

Recovered noise, true noise and final latents are in the server records (debug.record_path);
scripts/analyze_inversion.py compares them. Launched by sweep.sbatch for kind = "invert".

mode = "swap" runs X18 (imagined-future donor swap) instead, at strength 5, per (state, seed):

  P          base prompt, seed A; its video stream recorded (clamp=record)
  Q          base prompt, seed B; recorded                          (the donor: another seed)
  swapQ      base prompt, seed A, video stream replaced by Q's      -> do actions follow Q?
  noise      base prompt, seed A, video held at pure noise          -> does the future matter at all?
  for each modifier m in swap_modifiers:
    M_m        prompt with m, seed A; recorded                      (the modifier's own chunk)
    swapM_m    base prompt, seed A, video replaced by M_m's         -> is the video enough to carry m?
    clampP_m   prompt with m, seed A, video replaced by P's (E3)    -> does m act without its video?
Analysed by scripts/analyze_swap.py.

mode = "prompts" runs X12 (does language matter at all? CAG-style), at strength 5:
  P, P2      base prompt, two seeds (seed spread)
  pr{i}      prompts[i] with seed A; "" = empty prompt, {source}/{target} filled per scene,
             {base} = the base instruction. Analysed by scripts/analyze_swap.py (prompt shifts).
"""

from __future__ import annotations

import json
import logging
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tyro

from screen_modifiers import recorded_obs, screen_states  # same directory
from sim_evals.policies.dreamzero import derive_seed
from sim_evals.policies.ws_protocol import RoboArenaWsClient
from sim_evals.tasks import SCENES, compose_instruction

log = logging.getLogger("invert")


@dataclass
class InvertSpec:
    name: str
    episodes: list[str]
    seeds: int = 4
    strengths: list[float] = field(default_factory=lambda: [5.0, 1.0])
    steps: list[int] = field(default_factory=lambda: [16, 32])
    b1_draws: int = 3
    kind: str = "invert"
    mode: str = "invert"  # "invert" (E6 + B1) or "swap" (X18)
    swap_modifiers: list[str] = field(default_factory=lambda: ["lift_high", "place_left"])
    prompts: list[str] = field(default_factory=list)  # mode "prompts"
    description: str = ""

    @classmethod
    def load(cls, path: Path) -> InvertSpec:
        return cls(**tomllib.loads(path.read_text()))


@dataclass
class Config:
    spec: Path
    sweep_dir: Path
    n_tasks: int = 1
    task: int = 0
    host: str = "localhost"
    port: int = 8000


def plan(spec: InvertSpec) -> list[tuple[str, float, dict, str]]:
    """(name, strength, control extras, seed variant) in execution order (stores precede injects).
    Extras may carry "modifier" (prompt edit) and clamp settings ("clamp", "clamp_tag")."""
    if spec.mode == "prompts":
        return [("P", 5.0, {}, "base"), ("P2", 5.0, {}, "other")] + \
            [(f"pr{i}", 5.0, {"prompt": t}, "base") for i, t in enumerate(spec.prompts)]
    if spec.mode == "swap":
        qs = [("P", 5.0, {"clamp": "record", "clamp_tag": "P"}, "base"),
              ("Q", 5.0, {"clamp": "record", "clamp_tag": "Q"}, "other"),
              ("swapQ", 5.0, {"clamp": "replay", "clamp_tag": "Q"}, "base"),
              ("noise", 5.0, {"clamp": "noise"}, "base")]
        for m in spec.swap_modifiers:
            qs += [(f"M_{m}", 5.0, {"modifier": m, "clamp": "record", "clamp_tag": f"M_{m}"}, "base"),
                   (f"swapM_{m}", 5.0, {"clamp": "replay", "clamp_tag": f"M_{m}"}, "base"),
                   (f"clampP_{m}", 5.0, {"modifier": m, "clamp": "replay", "clamp_tag": "P"}, "base")]
        return qs
    qs = []
    for s in spec.strengths:
        w = f"w{s:g}"
        qs += [(f"{w}/P", s, {"store": "P"}, "base"), (f"{w}/P2", s, {}, "other")]
        for n in spec.steps:
            qs += [(f"{w}/E{n}", s, {"sampler": "euler", "n_steps": n, "store": f"E{n}"}, "base"),
                   (f"{w}/I{n}", s, {"sampler": "euler_inverse", "n_steps": n, "inject": f"E{n}",
                                     "store": f"I{n}"}, "base"),
                   (f"{w}/R{n}", s, {"sampler": "euler", "n_steps": n, "inject": f"I{n}"}, "base"),
                   (f"{w}/IP{n}", s, {"sampler": "euler_inverse", "n_steps": n, "inject": "P",
                                      "store": f"IP{n}"}, "base"),
                   (f"{w}/RP{n}", s, {"inject": f"IP{n}"}, "base")]
    for i in range(1, spec.b1_draws + 1):
        qs += [(f"b1/video{i}", 5.0, {}, f"video{i}"), (f"b1/action{i}", 5.0, {}, f"action{i}")]
    return qs


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = InvertSpec.load(cfg.spec)
    root = cfg.sweep_dir.parent
    units = [(e, c, sd) for e in spec.episodes for c in screen_states(root / e) for sd in range(spec.seeds)]
    mine = units[cfg.task::cfg.n_tasks]
    out = cfg.sweep_dir / "invert"
    out.mkdir(parents=True, exist_ok=True)
    res_path, arr_path = out / f"task{cfg.task:03d}.jsonl", out / f"task{cfg.task:03d}.npz"
    done_units = set()
    if res_path.exists():  # a unit's stored latents live on one server boot: redo partial units whole
        rows = [json.loads(line) for line in res_path.open()]
        n_per = len(plan(spec))
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["unit"]] = counts.get(r["unit"], 0) + 1
        done_units = {u for u, k in counts.items() if k >= n_per}
    arrays = dict(np.load(arr_path)) if arr_path.exists() else {}
    client = RoboArenaWsClient(cfg.host, cfg.port)
    t0 = time.time()
    with res_path.open("a") as res:
        for e, chunk, sd in mine:
            ep = root / e
            scene = json.loads((ep / "meta.json").read_text())["scene"]
            unit = f"s{scene}-c{chunk:02d}-seed{sd}"
            if unit in done_units:
                continue
            step, obs = recorded_obs(ep, chunk)
            seeds = {"base": (derive_seed(sd, e, chunk, "video"), derive_seed(sd, e, chunk, "action")),
                     "other": (derive_seed(sd + 1000, e, chunk, "video"), derive_seed(sd + 1000, e, chunk, "action"))}
            for i in range(1, spec.b1_draws + 1):
                seeds[f"video{i}"] = (derive_seed(sd, e, chunk, "video", i), seeds["base"][1])
                seeds[f"action{i}"] = (seeds["base"][0], derive_seed(sd, e, chunk, "action", i))
            for name, s, extra, sv in plan(spec):
                key = f"{unit}/{name}"
                tag = lambda t: f"{spec.name}/{unit}/w{s:g}/{t}"  # noqa: E731 - unit+strength-scoped tags
                ctl = {"video_seed": seeds[sv][0], "action_seed": seeds[sv][1], "cfg_scale": s,
                       "record": False, "chunk_index": 0}
                for k in ("store", "inject", "clamp_tag"):
                    if k in extra:
                        ctl[k] = tag(extra[k])
                ctl |= {k: v for k, v in extra.items() if k not in ("store", "inject", "clamp_tag", "modifier", "prompt")}
                sp_ = SCENES[scene]
                prompt = (extra["prompt"].format(base=sp_.instruction, source=sp_.source,
                                                 target=sp_.instruction.rstrip(".").rsplit(" ", 1)[-1])
                          if "prompt" in extra else compose_instruction(sp_.instruction, extra.get("modifier")))
                tq = time.perf_counter()
                r = client.infer({**obs, "prompt": prompt,
                                  "session_id": f"{spec.name}/{key}", "dz_control": ctl})
                arrays[f"{key}|actions"] = np.asarray(r["actions"], np.float32)
                d = r["debug"]
                res.write(json.dumps({"key": key, "unit": unit, "episode": e, "scene": scene, "chunk": chunk,
                                      "step": step, "seed": sd, "name": name, "cfg_scale": s, "prompt": prompt,
                                      "control": {k: v for k, v in ctl.items() if k != "record"},
                                      "record_path": d.get("record_path"), "dit_steps_run": d.get("dit_steps_run"),
                                      "clamp_misses": d.get("clamp_misses"),
                                      "rpc_s": time.perf_counter() - tq}) + "\n")
                res.flush()
            np.savez(arr_path, **arrays)
            log.info("unit %s done (%.0f s since start)", unit, time.time() - t0)
    client.close()


if __name__ == "__main__":
    main(tyro.cli(Config))
