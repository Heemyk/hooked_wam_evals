"""Open-loop modifier screen (X6 in docs/experiment_log.md): which manner modifiers move
DreamZero's planned actions, how that depends on guidance strength, on E4's modifier-only weight,
and on clamping the imagined video. No simulator: each query is one prediction at a recorded state.

States: from recorded episodes (cell dirs with chunks.npz), at four task phases each (approach,
just before grasp, mid-carry, just before release; each row carries its phase name). Grasp and
release come from the first gripper close by default (the X6 states); phase_source = "carry" in
the spec uses features.carry_phase instead, which skips missed grasps that were reopened.
Every query starts a fresh server session (the regime right after a prompt change). All conditions at one (state, seed) share the noise
seeds, so differences between conditions are paired; the spread across seeds is the baseline.

Arms per modifier m (see the screen spec, e.g. sweeps/x6_modifier_screen.toml):
  plain   the instruction "<base> <m>" at guidance strengths S
  e4      prompt <base>, third branch "<base> <m>", weight w (video only; some w also video+actions)
  clamp   "<base> <m>" at strength 5 with the video clamped to <base>'s plan at the same state/seed
plus <base> alone at every strength in S (strength 5 first: its plan is what clamping replays).

Launched like a sweep worker (infra/kempner/jobs/sweep.sbatch picks this script for kind="screen"):

  python scripts/screen_modifiers.py --spec sweeps/x6_modifier_screen.toml --sweep-dir runs/x6 \\
      --n-tasks 8 --task 0 --host localhost --port 8000

Writes <sweep-dir>/screen/task<k>.jsonl (one row per query) and task<k>.npz (actions and the
planned fingertip path per query). Resumable: queries whose arrays weren't saved are redone, and a
unit with clamp replays still pending is redone whole (the server forgets clamp references when it
restarts). Analyse with scripts/analyze_modifier_screen.py.
"""

from __future__ import annotations

import json
import logging
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tyro

from sim_evals.features import carry_phase, phases
from sim_evals.kinematics import tcp_position
from sim_evals.policies.dreamzero import DZ_H, DZ_W, derive_seed
from sim_evals.policies.ws_protocol import RoboArenaWsClient
from sim_evals.tasks import SCENES, compose_instruction, find_object

log = logging.getLogger("screen")


@dataclass(frozen=True)
class ScreenSpec:
    name: str
    episodes: tuple[str, ...]  # cell dirs, relative to the sweep dir's parent (the runs root)
    seeds: int = 4
    strengths: tuple[float, ...] = (1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0)
    e4_w: tuple[float, ...] = (-5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 15.0, 25.0)
    e4_both_w: tuple[float, ...] = (5.0, 10.0)  # E4 on video and actions
    primary: tuple[str, ...] = ("lift_high", "keep_low", "from_left", "from_right", "slower", "faster", "neutral")
    alternates: tuple[str, ...] = ("lift_high_alt", "keep_low_alt", "from_left_alt", "from_right_alt")
    alt_strengths: tuple[float, ...] = (5.0,)
    alt_e4_w: tuple[float, ...] = (5.0, 10.0)
    # how grasp and release are found in the recorded episode: "first_close" (first gripper close
    # and the next reopen; what X6, X18 and X10s used, so it stays the default for pairing with
    # them) or "carry" (features.carry_phase: the closed interval in which the object rises most,
    # so a missed grasp that was reopened doesn't count)
    phase_source: str = "first_close"
    kind: str = "screen"
    description: str = ""

    @classmethod
    def load(cls, path: Path) -> ScreenSpec:
        raw = tomllib.loads(path.read_text())
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


@dataclass(frozen=True)
class Query:
    name: str  # e.g. "lift_high/e4v10", "base/w5"
    modifier: str  # "none" for the base instruction
    arm: str  # base | plain | e4 | clamp
    prompt: str
    cfg_scale: float = 5.0
    mod_prompt: str | None = None
    mod_w: float | None = None
    mod_target: str = "video"
    clamp: str = "none"  # none | record | replay


def queries(spec: ScreenSpec, base: str) -> list[Query]:
    qs = [Query("base/w5", "none", "base", base, 5.0, clamp="record")]  # first: the plan to replay
    qs += [Query(f"base/w{s:g}", "none", "base", base, s) for s in spec.strengths if s != 5.0]
    qs.append(Query("base/clamp", "none", "clamp", base, 5.0, clamp="replay"))  # must equal base/w5 exactly

    def arms(m: str, strengths, e4_w, both_w, clamp: bool) -> list[Query]:
        text = compose_instruction(base, m)
        out = [Query(f"{m}/w{s:g}", m, "plain", text, s) for s in strengths]
        out += [Query(f"{m}/e4v{w:g}", m, "e4", base, 5.0, text, w) for w in e4_w]
        out += [Query(f"{m}/e4b{w:g}", m, "e4", base, 5.0, text, w, "both") for w in both_w]
        if clamp:
            out.append(Query(f"{m}/clamp", m, "clamp", text, 5.0, clamp="replay"))
        return out

    for m in spec.primary:
        qs += arms(m, spec.strengths, spec.e4_w, spec.e4_both_w, True)
    for m in spec.alternates:
        qs += arms(m, spec.alt_strengths, spec.alt_e4_w, (), False)
    return qs


PHASES = ("approach", "pre_grasp", "carry", "pre_release")


def grasp_release(ep: Path, source: str = "first_close") -> tuple[int | None, int | None]:
    """(grasp, release) steps of a recorded episode; see ScreenSpec.phase_source."""
    s = np.load(ep / "steps.npz")
    if source == "first_close":
        return phases(s["action"][:, -1])
    if source != "carry":
        raise ValueError(f"phase_source must be first_close or carry, not {source!r}")
    meta = json.loads((ep / "meta.json").read_text())
    src = find_object(meta["names"]["object_names"], SCENES[meta["scene"]].source)
    g, r, _ = carry_phase(s["action"][:, -1], s["object_pos"][:, src, 2])
    return g, r


def screen_phases(ep: Path, source: str = "first_close") -> list[tuple[str, int]]:
    """(phase, chunk index) at four phases of a recorded episode: approach, before grasp, carry,
    before release. Phases that land on the same chunk are merged ("pre_grasp+carry")."""
    s = np.load(ep / "steps.npz")
    n_chunks = len(np.load(ep / "chunks.npz")["step"])
    g, r = grasp_release(ep, source)
    if g is None:
        raise ValueError(f"{ep}: no grasp, pick another episode")
    r = r if r is not None else len(s["action"]) - 1
    steps = [g // 2, max(0, g - 8), (g + r) // 2, max(g, r - 8)]
    names: dict[int, list[str]] = {}
    for ph, st in zip(PHASES, steps):
        names.setdefault(min(n_chunks - 1, st // 8), []).append(ph)
    return [("+".join(names[c]), c) for c in sorted(names)]


def screen_states(ep: Path, source: str = "first_close") -> list[int]:
    """Chunk indices of screen_phases (the default reproduces the states X6, X18 and X10s used)."""
    return [c for _, c in screen_phases(ep, source)]


def recorded_obs(ep: Path, chunk: int) -> tuple[int, dict[str, np.ndarray]]:
    """Exact policy inputs at a recorded query: images as sent, joint and gripper state."""
    c = np.load(ep / "chunks.npz")
    obs = {f"observation/{k}": c[f"img/{k}"][chunk]
           for k in ("exterior_image_0_left", "exterior_image_1_left", "wrist_image_left")}
    for k, v in obs.items():
        if v.shape[:2] != (DZ_H, DZ_W):
            raise ValueError(f"{ep}: {k} recorded at {v.shape[:2]}, expected {(DZ_H, DZ_W)}")
    obs["observation/joint_position"] = c["state/joint_position"][chunk].astype(np.float64)
    obs["observation/gripper_position"] = c["state/gripper_position"][chunk].astype(np.float64)
    obs["observation/cartesian_position"] = np.zeros(6, np.float64)  # unused by DreamZero
    return int(c["step"][chunk]), obs


@dataclass
class Config:
    spec: Path
    sweep_dir: Path
    n_tasks: int = 1
    task: int = 0
    host: str = "localhost"
    port: int = 8000
    record_activations: bool = False  # ~5 MB per query pooled; off for a screen this size


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spec = ScreenSpec.load(cfg.spec)
    root = cfg.sweep_dir.parent
    units = []  # (episode, phase, chunk, seed): the sharding unit; all conditions of a unit run together
    for e in spec.episodes:
        for phase, chunk in screen_phases(root / e, spec.phase_source):
            units += [(e, phase, chunk, seed) for seed in range(spec.seeds)]
    mine = units[cfg.task::cfg.n_tasks]
    out_dir = cfg.sweep_dir / "screen"
    out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.sweep_dir / "screen_spec.json").write_text(json.dumps(asdict(spec), indent=2))
    res_path, arr_path = out_dir / f"task{cfg.task:03d}.jsonl", out_dir / f"task{cfg.task:03d}.npz"
    done = {json.loads(line)["key"] for line in res_path.open()} if res_path.exists() else set()
    arrays = dict(np.load(arr_path)) if arr_path.exists() else {}
    # Arrays are checkpointed once per unit, rows as they come: a query whose arrays didn't make
    # it to disk (interrupted mid-unit) is not done. The analysis keeps the last row per key.
    unsaved = {k for k in done if f"{k}|actions" not in arrays or f"{k}|tcp" not in arrays}
    if unsaved:
        log.info("%d queries in %s have no saved arrays; redoing them", len(unsaved), res_path.name)
    done -= unsaved
    client = RoboArenaWsClient(cfg.host, cfg.port)
    t_start = time.time()
    n_q = 0
    with res_path.open("a") as res:
        for e, phase, chunk, seed in mine:
            ep = root / e
            scene = json.loads((ep / "meta.json").read_text())["scene"]
            base = SCENES[scene].instruction
            step, obs = recorded_obs(ep, chunk)
            q0 = obs["observation/joint_position"][:7]
            vs, as_ = derive_seed(seed, e, chunk, "video"), derive_seed(seed, e, chunk, "action")
            # the episode (its path under the runs root) is in the key: two episodes may share a scene
            unit = f"{e.replace('/', '.')}-c{chunk:02d}-seed{seed}"
            arrays[f"{unit}|q0"] = q0.astype(np.float32)  # start joint state (planned-step metric)
            qs = queries(spec, base)
            pending = [q for q in qs if f"{unit}/{q.name}" not in done]
            if 0 < len(pending) < len(qs) and any(q.clamp != "none" for q in pending):
                # Partly done, and base/w5 (the clamp reference) or a clamp replay still to run: the
                # server keeps clamp references only for its own boot, so base/w5 must be recorded
                # again before any replay. Redo the whole unit on this boot.
                log.info("%s: resuming a unit with base/w5 or clamp replays pending; redoing all of it", unit)
                done -= {f"{unit}/{q.name}" for q in qs}
            for q in qs:
                key = f"{unit}/{q.name}"
                if key in done:
                    continue
                if q.clamp == "replay" and f"{unit}/base/w5" not in done:
                    raise RuntimeError(f"{key} needs {unit}/base/w5 recorded on this server boot first")
                ctl = {"video_seed": vs, "action_seed": as_, "cfg_scale": q.cfg_scale,
                       "record": cfg.record_activations, "chunk_index": 0}
                if q.clamp != "none":
                    ctl |= {"clamp": q.clamp, "clamp_tag": f"{spec.name}/{unit}"}
                if q.mod_w is not None:
                    ctl |= {"mod_w": q.mod_w, "mod_prompt": q.mod_prompt, "mod_target": q.mod_target}
                t0 = time.perf_counter()
                r = client.infer({**obs, "prompt": q.prompt, "session_id": f"{spec.name}/{key}",
                                  "dz_control": ctl})
                dt = time.perf_counter() - t0
                a = np.asarray(r["actions"], np.float32)
                arrays[f"{key}|actions"] = a
                arrays[f"{key}|tcp"] = tcp_position(np.vstack([q0[None], a[:, :7]])).astype(np.float32)
                d = r["debug"]
                res.write(json.dumps({
                    "key": key, "unit": unit, "episode": e, "scene": scene, "phase": phase, "chunk": chunk,
                    "step": step, "phase_source": spec.phase_source,
                    "seed": seed, **asdict(q), "rpc_s": dt,
                    "server": {k: d.get(k) for k in ("cfg_scale", "clamp", "clamp_misses", "action_cond_neg_gap",
                                                     "e4_mod_text_ratio", "mod_w", "dit_steps_run", "serving")},
                }) + "\n")
                res.flush()
                done.add(key)
                n_q += 1
                if n_q % 25 == 0:
                    log.info("%d queries this run (%.1f s each), at %s", n_q, (time.time() - t_start) / n_q, key)
            np.savez(arr_path, **arrays)  # checkpoint after each unit
    client.close()
    log.info("task %d done: %d new queries in %.0f s", cfg.task, n_q, time.time() - t_start)


if __name__ == "__main__":
    main(tyro.cli(Config))
