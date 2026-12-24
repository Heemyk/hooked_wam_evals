"""Sweep results: load finished cells and summarise them per condition. Standard library only,
so the dashboard (plain python3) and scripts/aggregate_sweep.py share it.

A cell directory holds cell.json (scene, seed, condition), meta.json and features.json (written
by the worker; sim_evals.features). Each condition is compared, paired on (scene, layout, seed), with its
baseline: for a modifier condition, the same settings without the modifier (so "slower, clamped"
is compared with "none, clamped", and E4's "lift_high, w=10" with plain "none"); for a condition
without a modifier, the reference (no modifier, strength 5).
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

NO_MODIFIER = "none"
# Shown in summaries, in this order. Each modifier's own metric is tasks.MODIFIERS[m].metric.
METRICS = ("time_to_success_s", "grasp_attempts", "lift_peak_obj_dz", "approach_lateral_dev_m", "approach_side_m",
           "cmd_joint_step_mean", "ee_speed_mean", "ee_speed_active_mean", "cmd_joint_step_active_mean",
           "jerk_sq_integral", "final_depth_m", "grasp_tilt_deg",
           "grasp_from_left", "grasp_fingers_along_x", "place_approach_from_left",
           "place_offset_y_m")


def condition_of(cell: dict) -> dict:
    """Condition fields from cell.json (current format nests them; the first sweeps didn't)."""
    c = cell.get("condition") or {"modifier": cell.get("modifier", NO_MODIFIER),
                                  "cfg_scale": cell.get("cfg_scale", 5.0)}
    return {"modifier": c.get("modifier", NO_MODIFIER), "cfg_scale": float(c.get("cfg_scale", 5.0)),
            "clamp": bool(c.get("clamp", False)), "mod_w": c.get("mod_w"),
            "mod_target": c.get("mod_target", "video")}


def condition_key(c: dict) -> str:
    k = f"{c['modifier'].replace(' ', '_')}-w{c['cfg_scale']:g}"
    if c["clamp"]:
        k += "-clamp"
    if c["mod_w"] is not None:
        k += f"-e4{c['mod_target'][0]}{c['mod_w']:g}"
    return k


def baseline_key(c: dict) -> str:
    if c["modifier"] == NO_MODIFIER:
        return condition_key({**c, "cfg_scale": 5.0, "clamp": False, "mod_w": None, "mod_target": "video"})
    return condition_key({**c, "modifier": NO_MODIFIER, "mod_w": None, "mod_target": "video"})


def spec_total(sp: dict) -> int:
    """Planned cells (closed-loop sweeps, grid or condition list) or queries (open-loop screens,
    ~4 states per episode) from a sweep.json / screen_spec.json."""
    if sp.get("kind") == "check":
        return 1
    if sp.get("kind") == "invert" and sp.get("mode") == "prompts":  # X12 queries
        return (2 + len(sp["prompts"])) * len(sp["episodes"]) * 4 * sp["seeds"]
    if sp.get("kind") == "invert" and sp.get("mode") == "swap":  # X18 queries
        return (4 + 3 * len(sp["swap_modifiers"])) * len(sp["episodes"]) * 4 * sp["seeds"]
    if sp.get("kind") == "invert":  # queries
        per = len(sp["strengths"]) * (2 + 5 * len(sp["steps"])) + 2 * sp["b1_draws"]
        return per * len(sp["episodes"]) * 4 * sp["seeds"]
    if sp.get("kind") == "screen":
        per_mod = len(sp["strengths"]) + len(sp["e4_w"]) + len(sp["e4_both_w"]) + 1
        per_alt = len(sp["alt_strengths"]) + len(sp["alt_e4_w"])
        per_unit = len(sp["strengths"]) + 1 + len(sp["primary"]) * per_mod + len(sp["alternates"]) * per_alt
        return per_unit * len(sp["episodes"]) * 4 * sp["seeds"]
    n_cond = len(sp["conditions"]) if "conditions" in sp else len(sp["cfg_scales"]) * len(sp["modifiers"])
    return len(sp["scenes"]) * len(sp.get("layouts") or [0]) * len(sp["seeds"]) * n_cond


def load_cells(sweep_dir: Path) -> list[dict]:
    """One row per finished cell: identity, condition, the meta summary and all features."""
    rows = []
    for meta_path in sorted((sweep_dir / "cells").glob("*/meta.json")):
        d = meta_path.parent
        if ".partial-" in d.name:  # unfinished (or killed) cell: meta.json is written before the rename
            continue
        try:
            cell = json.loads((d / "cell.json").read_text())
            meta = json.loads(meta_path.read_text())
            feats = json.loads((d / "features.json").read_text()) if (d / "features.json").exists() else {}
        except (OSError, json.JSONDecodeError):
            continue  # still being copied
        c = condition_of(cell)
        rows.append({
            "key": d.name, "scene": cell["scene"], "layout": cell.get("layout", 0), "seed": cell["seed"], **c, "condition": condition_key(c),
            "baseline": baseline_key(c), "n_steps": meta.get("n_steps"),
            "wall_time_s": meta.get("wall_time_s"), "instruction": (meta.get("schedule") or [[0, ""]])[-1][1],
            "videos": sorted(p.name for p in d.glob("*.mp4")), **feats,
        })
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _mean(xs: list) -> float:
    xs = [x for x in xs if _finite(x)]
    return statistics.fmean(xs) if xs else math.nan


def summarise(rows: list[dict]) -> list[dict]:
    """Per condition: n, success with a Wilson 95% interval, metric means, and for each metric
    the paired difference from the baseline condition (mean, and mean/SD = paired effect size d)."""
    by_cond: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    index = {(r["scene"], r["layout"], r["seed"], r["condition"]): r for r in rows}
    out = []
    for cond, rs in sorted(by_cond.items()):
        k = sum(bool(r.get("success")) for r in rs)
        lo, hi = wilson(k, len(rs))
        base = rs[0]["baseline"]
        s = {"condition": cond, "baseline": base if base != cond else None, "n": len(rs), "success_k": k,
             "success_rate": k / len(rs), "success_ci": [lo, hi],
             "strict_rate": sum(bool(r.get("success_strict")) for r in rs) / len(rs),
             **{f: rs[0][f] for f in ("modifier", "cfg_scale", "clamp", "mod_w", "mod_target")},
             "scenes": sorted({r["scene"] for r in rs}), "metrics": {}}
        for m in METRICS:
            entry = {"mean": _mean([r.get(m) for r in rs])}
            if base != cond:
                diffs = [r[m] - b[m] for r in rs if (b := index.get((r["scene"], r["layout"], r["seed"], base)))
                         and _finite(r.get(m)) and _finite(b.get(m))]
                if len(diffs) >= 2:
                    sd = statistics.stdev(diffs)
                    entry.update(diff=statistics.fmean(diffs), n_pairs=len(diffs),
                                 d=statistics.fmean(diffs) / sd if sd > 0 else math.nan)
            s["metrics"][m] = entry
        out.append(s)
    return out


def summary_markdown(name: str, summary: list[dict], done: int, total: int) -> str:
    head = "| condition | n | success (95% CI) | strict |" + "".join(f" {m} |" for m in METRICS)
    lines = [f"# Sweep {name}: {done}/{total} cells done", "",
             "Metric cells: mean, then [paired difference from the baseline condition, effect size d].",
             "Baseline: the same settings without the modifier; for no-modifier conditions, none-w5.", "",
             head, "|" + "---|" * (4 + len(METRICS))]
    for s in summary:
        lo, hi = s["success_ci"]
        cells = []
        for m in METRICS:
            e = s["metrics"][m]
            c = f"{e['mean']:.3g}"
            if "diff" in e:
                c += f" [{e['diff']:+.3g}, d={e['d']:+.2f}]"
            cells.append(c)
        lines.append(f"| {s['condition']} | {s['n']} | {s['success_k']}/{s['n']} ({lo:.0%}–{hi:.0%}) "
                     f"| {s['strict_rate']:.0%} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
