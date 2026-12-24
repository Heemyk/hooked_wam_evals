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
            if "noise" in q:
                o["noise_shift"].append(float(np.linalg.norm(q["noise"] - P)) / spread)
            for name in sorted(k for k in q if k.startswith("pr")):  # X12 prompt variants
                o[f"shift_{name}"].append(float(np.linalg.norm(q[name] - P)) / spread)
            for m in mods:
                if f"M_{m}" not in q:
                    continue
                M = q[f"M_{m}"]
                o[f"mod_effect_{m}"].append(float(np.linalg.norm(M - P)) / spread)
                if f"swapM_{m}" in q:
                    o[f"follow_mod_{m}"].append(proj(q[f"swapM_{m}"], P, M))
                if f"clampP_{m}" in q:
                    o[f"keep_mod_{m}"].append(proj(q[f"clampP_{m}"], P, M))
    summary = {ph: {k: {"mean": statistics.fmean(v), "median": statistics.median(v), "n": len(v)}
                    for k, v in sorted(o.items()) if v} for ph, o in out.items()}
    lines = ["# X18 imagined-future donor swap", "",
             "Projections: 0 = the recipient's own actions, 1 = the donor's. Shifts are in units of the "
             "seed-to-seed action distance.", "", "| phase | quantity | mean | median | n |", "|---|---|---|---|---|"]
    for ph in ["all", *PHASES]:
        for k, v in summary.get(ph, {}).items():
            lines.append(f"| {ph} | {k} | {v['mean']:.3f} | {v['median']:.3f} | {v['n']} |")
    (sweep / "summary.md").write_text("\n".join(lines) + "\n")
    (sweep / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
