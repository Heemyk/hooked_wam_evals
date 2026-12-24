"""Analyse the open-loop modifier screen (scripts/screen_modifiers.py) into summary.md / summary.json.

  python scripts/analyze_modifier_screen.py runs/x6-modifier-screen

Per query, metrics on the planned chunk (fingertip path from forward kinematics, start state
included):
  plan_lift   highest planned fingertip height minus the start height (m)       lift modifiers
  plan_side   mean sideways offset from the paired base plan, + = left of the     side modifiers
              base plan's direction of travel (m)
  plan_step   mean commanded joint step (rad per tick)                            speed modifiers
  act_dist    RMS joint difference from the paired base plan over the 8 executed steps (rad)

Every effect is paired: the same (state, seed) under the base instruction (at the same strength
for the plain arm; at strength 5 for E4 and clamped). It is divided by the seed spread: the SD
across seeds of the base plan's metric at that state (for act_dist: the mean RMS distance between
two seeds' base plans). |effect| ~ 1 means as large as changing the noise.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import tyro

from sim_evals.tasks import MODIFIERS

EXECUTED = 8  # actions executed per chunk in closed loop


def load(sweep_dir: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    rows, arrays = [], {}
    for f in sorted((sweep_dir / "screen").glob("task*.jsonl")):
        rows += [json.loads(line) for line in f.open()]
        npz = f.with_suffix(".npz")
        if npz.exists():
            arrays.update(dict(np.load(npz)))
    return [r for r in rows if f"{r['key']}|tcp" in arrays], arrays


def plan_metrics(tcp: np.ndarray, act: np.ndarray, start_q: np.ndarray) -> dict[str, float]:
    q = np.vstack([start_q[None], act[:, :7]])
    return {"plan_lift": float(tcp[:, 2].max() - tcp[0, 2]),
            "plan_step": float(np.linalg.norm(np.diff(q, axis=0), axis=1).mean())}


def main(sweep_dir: tyro.conf.Positional[Path]) -> None:
    rows, arr = load(sweep_dir)
    if not rows:
        raise SystemExit("no screen results yet")
    by_key = {r["key"]: r for r in rows}
    for r in rows:
        r.update(plan_metrics(arr[f"{r['key']}|tcp"], arr[f"{r['key']}|actions"], arr[f"{r['unit']}|q0"]))
    units = defaultdict(dict)
    for r in rows:
        units[r["unit"]][r["name"]] = r

    def paired_base(r: dict) -> dict | None:
        name = f"base/w{r['cfg_scale']:g}" if r["arm"] == "plain" else "base/w5"
        return units[r["unit"]].get(name)

    for r in rows:
        b = paired_base(r)
        if b is None:
            continue
        tcp, tb = arr[f"{r['key']}|tcp"], arr[f"{b['key']}|tcp"]
        u = tb[-1, :2] - tb[0, :2]
        left = np.array([-u[1], u[0]]) / (np.linalg.norm(u) + 1e-9)
        r["plan_side"] = float(((tcp[:, :2] - tb[:, :2]) @ left).mean())
        a, ab = arr[f"{r['key']}|actions"], arr[f"{b['key']}|actions"]
        r["act_dist"] = float(np.sqrt(((a[:EXECUTED, :7] - ab[:EXECUTED, :7]) ** 2).mean()))
        r["d_lift"] = r["plan_lift"] - b["plan_lift"]
        r["d_step"] = r["plan_step"] - b["plan_step"]

    # seed spread per state (scene, chunk), from the base plan at strength 5
    spread: dict[tuple, dict[str, float]] = {}
    by_state = defaultdict(list)
    for r in rows:
        if r["name"] == "base/w5":
            by_state[(r["scene"], r["chunk"])].append(r)
    for st, rs in by_state.items():
        if len(rs) < 2:
            continue
        acts = [arr[f"{r['key']}|actions"][:EXECUTED, :7] for r in rs]
        tcps = [arr[f"{r['key']}|tcp"] for r in rs]
        side_pairs = []
        for (i, j) in combinations(range(len(rs)), 2):
            u = tcps[i][-1, :2] - tcps[i][0, :2]
            left = np.array([-u[1], u[0]]) / (np.linalg.norm(u) + 1e-9)
            side_pairs.append(abs(((tcps[j][:, :2] - tcps[i][:, :2]) @ left).mean()))
        spread[st] = {
            "lift": float(np.std([r["plan_lift"] for r in rs], ddof=1)),
            "step": float(np.std([r["plan_step"] for r in rs], ddof=1)),
            "side": float(np.mean(side_pairs)),
            "dist": float(np.mean([np.sqrt(((acts[i] - acts[j]) ** 2).mean())
                                   for i, j in combinations(range(len(rs)), 2)])),
        }

    def eff(r: dict, metric: str) -> float:
        sp = spread.get((r["scene"], r["chunk"]))
        if sp is None:
            return math.nan
        m = {"lift": "d_lift", "step": "d_step", "side": "plan_side", "dist": "act_dist"}[metric]
        v = r.get(m)
        return v / sp[metric] if v is not None and sp[metric] > 0 else math.nan

    own = {k: {"lift_peak_obj_dz": "lift", "approach_lateral_dev_m": "side", "cmd_joint_step_mean": "step"}.get(
        m.metric, "dist") for k, m in MODIFIERS.items()}
    # aggregate: modifier x arm-level
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["modifier"] == "none":
            continue
        level = r["name"].split("/", 1)[1]
        agg[r["modifier"]][level].append(r)

    def cell(rs: list[dict], metric: str) -> str:
        e = [eff(r, metric) for r in rs]
        e = [x for x in e if math.isfinite(x)]
        if not e:
            return "–"
        m, se = float(np.mean(e)), float(np.std(e, ddof=1) / math.sqrt(len(e))) if len(e) > 1 else math.nan
        return f"{m:+.2f}±{se:.2f}"

    out = [f"# Open-loop modifier screen: {len(rows)} queries, {len(units)} (state, seed) units", "",
           "Each cell: mean ± s.e. over (state, seed) of the paired effect on the modifier's own planned"
           " metric, in units of seed spread. Own metric: lift → plan_lift, side → plan_side, speed → plan_step,"
           " neutral → act_dist (any change). |effect| ≳ 1 = as large as a noise change.", ""]
    levels_plain = sorted({lv for m in agg for lv in agg[m] if lv.startswith("w")}, key=lambda s: float(s[1:]))
    levels_e4 = sorted({lv for m in agg for lv in agg[m] if lv.startswith("e4v")}, key=lambda s: float(s[3:]))
    levels_both = sorted({lv for m in agg for lv in agg[m] if lv.startswith("e4b")}, key=lambda s: float(s[3:]))
    for title, levels in [("Modifier in the prompt, by guidance strength (vs base at the same strength)", levels_plain),
                          ("E4 modifier-only guidance on video, by weight w (vs base at strength 5)", levels_e4),
                          ("E4 on video and actions, by w; and clamped to the base plan (strength 5)",
                           levels_both + ["clamp"])]:
        out += [f"## {title}", "", "| modifier | metric | " + " | ".join(levels) + " |",
                "|---|---|" + "---|" * len(levels)]
        for m in sorted(agg):
            met = own.get(m, "dist")
            out.append(f"| {m} | {met} | " + " | ".join(cell(agg[m].get(lv, []), met) for lv in levels) + " |")
        out.append("")
    out += ["## Any change at all: action distance from the paired base / seed distance", "",
            "| modifier | " + " | ".join(["w5", "e4v5", "e4v10", "e4v25", "clamp"]) + " |", "|---|" + "---|" * 5]
    for m in sorted(agg):
        out.append(f"| {m} | " + " | ".join(cell(agg[m].get(lv, []), "dist") for lv in
                                          ["w5", "e4v5", "e4v10", "e4v25", "clamp"]) + " |")
    # By phase (the 4 recorded states per episode: approach, before grasp, carry, before release),
    # median instead of mean: a few states with very large effects dominate the means above.
    phase_names = ["approach", "pre-grasp", "carry", "pre-release"]
    chunks_of = defaultdict(set)
    for r in rows:
        chunks_of[r["episode"]].add(r["chunk"])
    for r in rows:
        r["phase"] = sorted(chunks_of[r["episode"]]).index(r["chunk"])
    lv_phase = ["e4v5", "e4v10", "e4v15", "e4v25", "e4b10"]
    out += ["## By phase: median paired effect on the modifier's own metric (seed-spread units)", "",
            "Rows: modifier × phase. Median over (state, seed) units, so single extreme states don't dominate.", "",
            "| modifier | phase | n | " + " | ".join(lv_phase) + " |", "|---|---|---|" + "---|" * len(lv_phase)]
    for m in sorted(agg):
        if m.endswith("_alt"):
            continue
        met = own.get(m, "dist")
        for ph, phn in enumerate(phase_names):
            cells_ = []
            n = 0
            for lv in lv_phase:
                e = [eff(r, met) for r in agg[m].get(lv, []) if r["phase"] == ph]
                e = [x for x in e if math.isfinite(x)]
                n = max(n, len(e))
                cells_.append(f"{np.median(e):+.2f}" if e else "–")
            out.append(f"| {m} | {phn} | {n} | " + " | ".join(cells_) + " |")
    out.append("")
    ratios = defaultdict(list)
    for r in rows:
        x = (r.get("server") or {}).get("e4_mod_text_ratio")
        if x is not None:
            ratios[r["name"].split("/", 1)[1]].append(x)
    out += ["", "## E4 diagnostics: |v_{l+mod} - v_l| / |v_l - v_neg| (video), mean over queries", "",
            " · ".join(f"{lv}: {np.mean(v):.3f}" for lv, v in sorted(ratios.items())), ""]
    w0 = [r for r in rows if r["name"].endswith("/e4v0") or r["name"] == "base/clamp"]
    if w0:
        exact = sum(1 for r in w0 if (b := units[r["unit"]].get("base/w5")) is not None and
                    np.array_equal(arr[f"{r['key']}|actions"], arr[f"{b['key']}|actions"]))
        out += [f"Exactness: E4 at w = 0 and base clamped to its own plan reproduced base/w5 exactly in "
                f"{exact}/{len(w0)} queries (must be all).", ""]
    (sweep_dir / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    tyro.cli(main)
