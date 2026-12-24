"""X18 analysis: do actions follow a swapped-in imagined future?

For each (state, seed) unit, actions (24 x 7 joints) of:
  P (recipient), Q (donor seed), swapQ (P's noise, Q's video), noise (video held at noise),
  M_m (modifier prompt), swapM_m (base prompt, M_m's video), clampP_m (modifier prompt, P's video).

Reported, per phase and overall:
  follow_seed   = projection of swapQ - P onto Q - P (0 = recipient's actions, 1 = donor's)
  follow_mod_m  = projection of swapM_m - P onto M_m - P (video alone carries the modifier?)
  keep_mod_m    = projection of clampP_m - P onto M_m - P (modifier still acts without its video?)
  noise_shift   = |noise - P| / |Q - P| (1 = as different as a fresh seed)
Plus the size of the modifier effect, |M_m - P| / |Q - P|. Writes summary.md / summary.json.

  python scripts/analyze_swap.py $RUNS/x18-donor-swap
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHASES = ["approach", "pre_grasp", "carry", "pre_release"]  # screen_states order (duplicates merged)


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def proj(x: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    d = (q - p).ravel()
    n = float(d @ d)
    return float((x - p).ravel() @ d / n) if n > 1e-12 else float("nan")


def main(sweep: Path) -> None:
    rows, arrays = [], {}
    for f in sorted((sweep / "invert").glob("task*.jsonl")):
        rows += [json.loads(line) for line in f.open()]
        npz = f.with_suffix(".npz")
        if npz.exists():
            arrays |= dict(np.load(npz))
    units = defaultdict(dict)
    meta = {}
    for r in rows:
        a = arrays.get(f"{r['key']}|actions")
        if a is not None:
            units[r["unit"]][r["name"]] = a[:, :7].astype(np.float64)
            meta[r["unit"]] = r
    chunks_by_ep = defaultdict(set)
    for u, r in meta.items():
        chunks_by_ep[r["episode"]].add(r["chunk"])
    def phase(u):
        r = meta[u]
        return PHASES[sorted(chunks_by_ep[r["episode"]]).index(r["chunk"])]
    mods = sorted({n[2:] for q in units.values() for n in q if n.startswith("M_")})
    out = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(list)  # all phases: sum((x - p) . d) / sum(d . d), robust to small |d|
    misses = sum(int(r.get("clamp_misses", 0) or 0) for r in rows)
    assert misses == 0, f"{misses} replay steps found no recorded latents (fell back to own latents)"
    for u, q in units.items():
        if "Q" not in q and "P2" in q:
            q["Q"] = q["P2"]  # X12: the other-seed query is the spread reference
        if not {"P", "Q"} <= q.keys():
            continue
        P, Q = q["P"], q["Q"]
        spread = float(np.linalg.norm(Q - P)) or float("nan")
        for ph in (phase(u), "all"):
            o = out[ph]
            if "swapQ" in q:
                o["follow_seed"].append(proj(q["swapQ"], P, Q))
                # magnitudes too: a projection of 0 can hide a large move orthogonal to Q - P
                o["swapQ_from_P"].append(dist(q["swapQ"], P) / spread)
                o["swapQ_from_Q"].append(dist(q["swapQ"], Q) / spread)
                pooled["follow_seed"].append((q["swapQ"] - P, Q - P))
            if "noise" in q:
                o["noise_shift"].append(float(np.linalg.norm(q["noise"] - P)) / spread)
            prs = sorted((k for k in q if k.startswith("pr")), key=lambda k: int(k[2:]))
            for name in prs:  # prompts mode (X12, X10s)
                o[f"shift_{name}"].append(float(np.linalg.norm(q[name] - P)) / spread)
            # prompts after the first come in opposite pairs (pr1/pr2, pr3/pr4, ...; X10s): how far
            # apart the two wordings put the actions
            for i in range(1, len(prs) - 1, 2):
                a_, b_ = prs[i], prs[i + 1]
                o[f"pair_{a_}_{b_}"].append(dist(q[a_], q[b_]) / spread)
            for m in mods:
                if f"M_{m}" not in q:
                    continue
                M = q[f"M_{m}"]
                o[f"mod_effect_{m}"].append(dist(M, P) / spread)
                if f"swapM_{m}" in q:
                    o[f"follow_mod_{m}"].append(proj(q[f"swapM_{m}"], P, M))
                    o[f"swapM_{m}_from_P"].append(dist(q[f"swapM_{m}"], P) / spread)
                    o[f"swapM_{m}_from_M"].append(dist(q[f"swapM_{m}"], M) / spread)
                    pooled[f"follow_mod_{m}"].append((q[f"swapM_{m}"] - P, M - P))
                if f"clampP_{m}" in q:
                    o[f"keep_mod_{m}"].append(proj(q[f"clampP_{m}"], P, M))
                    # seed-spread units, comparable with X6's 0.03-0.04 clamp result
                    o[f"clampP_{m}_from_P"].append(dist(q[f"clampP_{m}"], P) / spread)
                    pooled[f"keep_mod_{m}"].append((q[f"clampP_{m}"] - P, M - P))
    pooled_proj = {k: float(sum(float((x * d).sum()) for x, d in v) / sum(float((d * d).sum()) for _, d in v))
                   for k, v in pooled.items() if v}
    summary = {ph: {k: {"mean": statistics.fmean(v), "median": statistics.median(v), "n": len(v)}
                    for k, v in sorted(o.items()) if v} for ph, o in out.items()}
    lines = [f"# {sweep.name}: open-loop swap / prompt screen", "",
             "Projections: 0 = the recipient's own actions, 1 = the donor's. Shifts are in units of the "
             "seed-to-seed action distance.", "", "| phase | quantity | mean | median | n |", "|---|---|---|---|---|"]
    for ph in ["all", *PHASES]:
        for k, v in summary.get(ph, {}).items():
            lines.append(f"| {ph} | {k} | {v['mean']:.3f} | {v['median']:.3f} | {v['n']} |")
    if pooled_proj:
        lines += ["", "Pooled projections (all phases, sum of dot products / sum of squared norms):", ""]
        lines += [f"- {k}: {v:.3f}" for k, v in sorted(pooled_proj.items())]
        lines += ["", "swapQ keeps P's action noise, so even a perfect video follower sits a little off Q: "
                  "swapQ_from_Q measures how much the action noise still matters with the video fixed."]
    summary["pooled"] = {k: {"mean": v, "median": v, "n": len(pooled[k])} for k, v in pooled_proj.items()}
    (sweep / "summary.md").write_text("\n".join(lines) + "\n")
    (sweep / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
