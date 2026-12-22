"""Summarise an open-loop screen (scripts/screen_open_loop.py) against the seed-to-seed spread.

Per state, every effect is paired by seed (same noise) and divided by the base condition's
seed spread at that state, so ~1 means "as big as changing the noise", << 1 means no effect.

  python scripts/analyze_screen.py runs/screen          # numpy only; runs on a laptop

Measures on the returned 24-step joint-position chunk (first 7 dims = arm joints, rad):
  dist     RMS joint difference over the 8 executed steps, between two chunks
  speed    mean joint-space speed over the 24 planned steps (rad/s at 15 Hz)
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tyro

HZ = 15
EXECUTED = 8


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a[:EXECUTED, :7] - b[:EXECUTED, :7]) ** 2)))


def speed(a: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(np.diff(a[:, :7], axis=0), axis=1)) * HZ)


# (label, condition, reference condition, measure)
COMPARISONS = [
    ("E1 strength 1 vs 5", "base_w1", "base_w5", "dist"),
    ("E1 strength 3 vs 5", "base_w3", "base_w5", "dist"),
    ("E1 strength 7 vs 5", "base_w7", "base_w5", "dist"),
    ("E2 other prompt, free", "alt_w5", "base_w5", "dist"),
    ("E2 other prompt, video clamped", "alt_w5_clamped", "base_w5", "dist"),
    ("E3 'slowly' speed change, strength 5", "slow_w5", "base_w5", "speed"),
    ("E3 'slowly' speed change, strength 1", "slow_w1", "base_w1", "speed"),
    ("E3 'slowly' speed change, video clamped", "slow_w5_clamped", "base_w5", "speed"),
]


def main(screen_dir: tyro.conf.Positional[Path]) -> None:
    rows = [json.loads(line) for line in (screen_dir / "results.jsonl").open()]
    acts = np.load(screen_dir / "actions.npz")
    by = {(r["chunk"], r["seed"], r["condition"]): acts[r["key"]] for r in rows}
    chunks = sorted({r["chunk"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})

    def spread(chunk: int, cond: str, measure: str) -> float:
        """Seed-to-seed baseline: mean pairwise dist, or SD of speed, within one condition."""
        xs = [by[(chunk, s, cond)] for s in seeds if (chunk, s, cond) in by]
        if measure == "dist":
            return float(np.mean([dist(a, b) for a, b in itertools.combinations(xs, 2)]))
        return float(np.std([speed(a) for a in xs], ddof=1))

    lines = ["| Comparison | effect / seed spread (mean over states) | per state | raw effect |", "|---|---|---|---|"]
    for label, cond, ref, measure in COMPARISONS:
        ratios, raws = [], []
        for c in chunks:
            pairs = [(by[(c, s, cond)], by[(c, s, ref)]) for s in seeds
                     if (c, s, cond) in by and (c, s, ref) in by]
            if len(pairs) < 2:
                continue
            if measure == "dist":
                raw = float(np.mean([dist(a, b) for a, b in pairs]))
            else:  # signed: negative = slower than the reference
                raw = float(np.mean([speed(a) - speed(b) for a, b in pairs]))
            raws.append(raw)
            ratios.append(raw / max(spread(c, ref, measure), 1e-9))
        if not ratios:
            continue
        unit = "rad RMS" if measure == "dist" else "rad/s"
        lines.append(f"| {label} | {np.mean(ratios):+.2f} | {' '.join(f'{r:+.2f}' for r in ratios)} "
                     f"| {np.mean(raws):+.4f} {unit} |")

    gaps = defaultdict(list)
    for r in rows:
        if r["server"]["action_cond_neg_gap"] is not None:
            gaps[r["condition"]].append(r["server"]["action_cond_neg_gap"])
    misses = sum(r["server"]["clamp_misses"] for r in rows if r["clamp"] == "replay")
    gap_lines = ["| Condition | mean conditional-vs-negative action gap (relative) |", "|---|---|"]
    gap_lines += [f"| {k} | {np.mean(v):.3f} |" for k, v in sorted(gaps.items())]

    report = "\n".join([
        f"# Open-loop screen: {len(rows)} queries, states (chunk index) {chunks}, seeds {seeds}", "",
        "Effects are paired by seed and divided by the seed-to-seed spread of the reference condition "
        "at the same state (dist: mean pairwise RMS; speed: SD across seeds). |ratio| < ~0.5: within "
        "noise; > ~1: at least as large as changing the noise.", "", *lines, "",
        "Gap between the action velocity predicted with the prompt and with the negative prompt "
        "(computed by DreamZero, then discarded for actions): 0 = language doesn't move actions.", "",
        *gap_lines, "", f"Clamped replay steps without a reference latent (DiT-cache mismatch): {misses}",
    ])
    (screen_dir / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    tyro.cli(main)
