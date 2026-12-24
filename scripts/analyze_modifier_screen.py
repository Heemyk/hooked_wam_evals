"""Analyse the open-loop modifier screen (scripts/screen_modifiers.py) into summary.md.

  python scripts/analyze_modifier_screen.py runs/x6-modifier-screen

Per query, metrics on the planned chunk (fingertip path from forward kinematics, start state
included, robot base frame: +x forward, +y left):
  plan_lift   highest planned fingertip height minus the start height (m)       lift modifiers
  plan_side   mean sideways offset from the paired base plan along robot +y,     side modifiers
              + = robot's left (m). A fixed direction: the base plan's own travel
              direction is noise near grasp and release, where it moves ~1 cm
  plan_step   mean commanded joint step (rad per tick; reported as rad/s at 15 Hz) speed modifiers
  act_dist    RMS joint difference from the paired base plan over the 8 executed steps (rad)

Every effect is paired: the same (state, seed) under the base instruction (at the same strength
for the plain arm; at strength 5 for E4 and clamped). It is divided by the seed spread of the base
plan at that strength, pooled over the states of a phase (RMS of the per-state SDs across seeds;
for act_dist, RMS of the mean distance between two seeds' base plans): a per-state SD from 4 seeds
is too noisy to divide by. |effect| ~ 1 means as large as changing the noise. Raw units (cm,
rad/s, rad) are printed next to every ratio, and the pooled spreads and base travel per phase are
tabulated, because spreads near zero (lift during approach) make ratios meaningless.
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
CONTROL_HZ = 15.0
PHASES = ("approach", "pre_grasp", "carry", "pre_release")  # screen_modifiers.PHASES
METRICS = ("lift", "side", "step", "dist")
RAW = {"lift": "d_lift", "step": "d_step", "side": "plan_side", "dist": "act_dist"}
UNIT = {"lift": (100.0, "cm", 2), "side": (100.0, "cm", 2), "step": (CONTROL_HZ, "rad/s", 3), "dist": (1.0, "rad", 3)}


def load(sweep_dir: Path) -> tuple[list[dict], dict[str, np.ndarray], str]:
    """Rows with saved arrays (last row per key: a resumed screen re-runs some queries), the
    arrays, and a one-line account of what was dropped."""
    rows, arrays = [], {}
    for f in sorted((sweep_dir / "screen").glob("task*.jsonl")):
        rows += [json.loads(line) for line in f.open()]
        npz = f.with_suffix(".npz")
        if npz.exists():
            arrays.update(dict(np.load(npz)))
    last = {r["key"]: r for r in rows}
    kept = [r for r in last.values() if f"{r['key']}|tcp" in arrays and f"{r['key']}|actions" in arrays]
    note = (f"{len(rows)} rows read; dropped {len(rows) - len(last)} duplicate rows (re-run queries, last kept) "
            f"and {len(last) - len(kept)} rows without saved arrays")
    print(note)
    return kept, arrays, note


def plan_metrics(tcp: np.ndarray, act: np.ndarray, start_q: np.ndarray) -> dict[str, float]:
    q = np.vstack([start_q[None], act[:, :7]])
    return {"plan_lift": float(tcp[:, 2].max() - tcp[0, 2]),
            "plan_y": float(tcp[:, 1].mean()),
            "plan_step": float(np.linalg.norm(np.diff(q, axis=0), axis=1).mean())}


def assign_phases(rows: list[dict]) -> str:
    """Rows from screens before rows carried their phase: label by chunk order within the episode
    (only when the episode has 4 distinct state chunks; otherwise "unknown")."""
    chunks_of = defaultdict(set)
    for r in rows:
        chunks_of[r["episode"]].add(r["chunk"])
    n_old = 0
    for r in rows:
        if "phase" not in r:
            n_old += 1
            ch = sorted(chunks_of[r["episode"]])
            r["phase"] = PHASES[ch.index(r["chunk"])] if len(ch) == len(PHASES) else "unknown"
    return f"{n_old} rows without a recorded phase, labelled by chunk order" if n_old else ""


def phase_order(names) -> list[str]:
    return sorted(set(names), key=lambda p: (PHASES.index(p.split("+")[0]) if p.split("+")[0] in PHASES
                                              else len(PHASES), p))


def main(sweep_dir: tyro.conf.Positional[Path]) -> None:
    rows, arr, load_note = load(sweep_dir)
    if not rows:
        raise SystemExit("no screen results yet")
    phase_note = assign_phases(rows)
    for r in rows:
        r.update(plan_metrics(arr[f"{r['key']}|tcp"], arr[f"{r['key']}|actions"], arr[f"{r['unit']}|q0"]))
    units = defaultdict(dict)
    for r in rows:
        units[r["unit"]][r["name"]] = r

    def spread_cfg(r: dict) -> float:
        return float(r["cfg_scale"]) if r["arm"] == "plain" else 5.0

    def paired_base(r: dict) -> dict | None:
        return units[r["unit"]].get(f"base/w{spread_cfg(r):g}")

    for r in rows:
        b = paired_base(r)
        if b is None:
            continue
        tcp, tb = arr[f"{r['key']}|tcp"], arr[f"{b['key']}|tcp"]
        r["plan_side"] = float((tcp[:, 1] - tb[:, 1]).mean())  # robot +y = left
        a, ab = arr[f"{r['key']}|actions"], arr[f"{b['key']}|actions"]
        r["act_dist"] = float(np.sqrt(((a[:EXECUTED, :7] - ab[:EXECUTED, :7]) ** 2).mean()))
        r["d_lift"] = r["plan_lift"] - b["plan_lift"]
        r["d_step"] = r["plan_step"] - b["plan_step"]

    # Seed spread per state and strength, from the base plan at that strength: key
    # (episode, scene, chunk, cfg_scale). Then pooled over the states of a phase (RMS).
    by_state = defaultdict(list)
    for r in rows:
        if r["arm"] == "base" and r["name"].startswith("base/w"):
            by_state[(r["episode"], r["scene"], r["chunk"], float(r["cfg_scale"]))].append(r)
    var_by = defaultdict(lambda: defaultdict(list))  # (phase, cfg) -> metric -> per-state variances
    for (_, _, _, cfg), rs in by_state.items():
        if len(rs) < 2:
            continue
        acts = [arr[f"{r['key']}|actions"][:EXECUTED, :7] for r in rs]
        v = var_by[(rs[0]["phase"], cfg)]
        v["lift"].append(np.var([r["plan_lift"] for r in rs], ddof=1))
        v["step"].append(np.var([r["plan_step"] for r in rs], ddof=1))
        v["side"].append(np.var([r["plan_y"] for r in rs], ddof=1))
        v["dist"].append(np.mean([np.sqrt(((acts[i] - acts[j]) ** 2).mean())
                                  for i, j in combinations(range(len(rs)), 2)]) ** 2)
    pooled = {k: {m: float(np.sqrt(np.mean(v[m]))) for m in METRICS} | {"n": len(v["lift"])}
              for k, v in var_by.items()}
    # The unit for effects: one spread per metric and strength, pooled over every state. Per-phase
    # spreads (tabulated below) can be ~0 where a metric doesn't vary (lift before the grasp), and
    # dividing by them turned millimetre changes into "tens of seed spreads" (2026-12-24).
    by_cfg = defaultdict(lambda: defaultdict(list))
    for (ph, cfg), v in var_by.items():
        for m in METRICS:
            by_cfg[cfg][m] += v[m]
    pooled_all = {cfg: {m: float(np.sqrt(np.mean(v[m]))) for m in METRICS} for cfg, v in by_cfg.items()}

    def eff(r: dict, metric: str) -> float:
        sp = pooled_all.get(spread_cfg(r))
        v = r.get(RAW[metric])
        return v / sp[metric] if sp is not None and v is not None and sp[metric] > 0 else math.nan

    def raw(r: dict, metric: str) -> float:
        v = r.get(RAW[metric])
        return v * UNIT[metric][0] if v is not None else math.nan

    def fmt_raw(x: float, metric: str) -> str:
        return f"{x:+.{UNIT[metric][2]}f} {UNIT[metric][1]}"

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
        pairs = [(eff(r, metric), raw(r, metric)) for r in rs]
        pairs = [(e, x) for e, x in pairs if math.isfinite(e)]
        if not pairs:
            return "–"
        e = [p[0] for p in pairs]
        m, se = float(np.mean(e)), float(np.std(e, ddof=1) / math.sqrt(len(e))) if len(e) > 1 else math.nan
        return f"{m:+.2f}±{se:.2f} ({fmt_raw(float(np.mean([p[1] for p in pairs])), metric)})"

    phases_seen = phase_order(r["phase"] for r in rows)
    out = [f"# Open-loop modifier screen: {len(rows)} queries, {len(units)} (state, seed) units", "",
           f"Loaded: {load_note}." + (f" {phase_note}." if phase_note else ""), "",
           "Each cell: mean ± s.e. over (state, seed) of the paired effect on the modifier's own planned"
           " metric, in units of seed spread (RMS over all states, at the paired base's strength: one scale"
           " per metric, so phases compare), then the mean raw effect. Own metric: lift → plan_lift, side → plan_side"
           " (robot +y, + = left), speed → plan_step, neutral → act_dist (any change)."
           " |effect| ≳ 1 = as large as a noise change.", "",
           "## Seed spread (pooled over the states of each phase) and base travel, base plan at strength 5", "",
           "| phase | states | lift | side | step | dist | base travel, median (range) |",
           "|---|---|---|---|---|---|---|"]
    for ph in phases_seen:
        sp = pooled.get((ph, 5.0))
        travel = [100 * float(np.linalg.norm(t[-1, :2] - t[0, :2])) for r in rows
                  if r["name"] == "base/w5" and r["phase"] == ph for t in [arr[f"{r['key']}|tcp"]]]
        tr = f"{np.median(travel):.1f} cm ({min(travel):.1f}–{max(travel):.1f})" if travel else "–"
        cells_ = ["–"] * 4 if sp is None else [f"{sp[m] * UNIT[m][0]:.{UNIT[m][2]}f} {UNIT[m][1]}" for m in METRICS]
        out.append(f"| {ph} | {0 if sp is None else sp['n']} | " + " | ".join(cells_) + f" | {tr} |")
    out.append("")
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
    # By phase (each row's recorded phase), median instead of mean: a few states with very large
    # effects dominate the means above.
    lv_phase = ["e4v5", "e4v10", "e4v15", "e4v25", "e4b10"]
    out += ["", "## By phase: median paired effect on the modifier's own metric (seed-spread units, raw)", "",
            "Rows: modifier × phase. Median over (state, seed) units, so single extreme states don't dominate.", "",
            "| modifier | phase | n | " + " | ".join(lv_phase) + " |", "|---|---|---|" + "---|" * len(lv_phase)]
    for m in sorted(agg):
        if m.endswith("_alt"):
            continue
        met = own.get(m, "dist")
        for phn in phases_seen:
            cells_ = []
            n = 0
            for lv in lv_phase:
                pairs = [(eff(r, met), raw(r, met)) for r in agg[m].get(lv, []) if r["phase"] == phn]
                pairs = [p for p in pairs if math.isfinite(p[0])]
                n = max(n, len(pairs))
                cells_.append(f"{np.median([p[0] for p in pairs]):+.2f} "
                              f"({fmt_raw(float(np.median([p[1] for p in pairs])), met)})" if pairs else "–")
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
