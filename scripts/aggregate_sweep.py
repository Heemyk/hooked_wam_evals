"""Summarise a sweep: one row per cell (features.csv) and a per-condition table (summary.md).

  python scripts/aggregate_sweep.py runs/e1e3-closed-loop [--recompute]

Reads each cell's features.json (written by the worker). --recompute rebuilds them from steps.npz
(numpy; use after changing sim_evals.features or the placement rule in sim_evals.tasks).
See sim_evals.results for the paired comparisons.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import tyro

from sim_evals.results import load_cells, spec_total, summarise, summary_markdown


def main(sweep_dir: tyro.conf.Positional[Path], recompute: bool = False) -> None:
    if recompute:
        from sim_evals.features import write_features

        for meta in sorted((sweep_dir / "cells").glob("*/meta.json")):
            if ".partial-" not in meta.parent.name and (meta.parent / "steps.npz").exists():
                write_features(meta.parent)
    rows = load_cells(sweep_dir)
    if not rows:
        raise SystemExit("no finished cells yet")
    cols = sorted({k for r in rows for k in r if k != "videos"},
                  key=lambda k: (k not in ("key", "scene", "seed", "condition"), k))
    with (sweep_dir / "features.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    spec = json.loads((sweep_dir / "sweep.json").read_text())
    total = spec_total(spec)
    summary = summarise(rows)
    report = summary_markdown(spec["name"], summary, len(rows), total)
    (sweep_dir / "summary.md").write_text(report)
    (sweep_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(report)


if __name__ == "__main__":
    tyro.cli(main)
