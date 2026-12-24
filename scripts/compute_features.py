"""Compute behaviour features for every episode under one or more run dirs -> CSV.

  python scripts/compute_features.py runs/A1 --out runs/A1/features.csv
No Isaac Sim needed; run it on a laptop after syncing runs/ (minus videos) from S3.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import tyro

from sim_evals.features import episode_features


def main(roots: list[Path], out: Path = Path("features.csv")) -> None:
    rows = []
    for root in roots:
        for meta in sorted(root.rglob("episodes/ep_*/meta.json")):
            ep = meta.parent
            run = json.loads((ep.parent.parent / "run.json").read_text())
            m = json.loads(meta.read_text())
            row = {"run": str(ep.parent.parent), "episode": m["episode"], "seed": m["seed"],
                   "scene": m["scene"], "modifier": m["modifier"] or "",
                   "policy": run["policy"]["policy"],
                   "first_success_step": m.get("first_success_step", -1),
                   **{f"variant_{k}": v for k, v in m.get("variant", {}).items()},
                   **episode_features(ep, segment_start=m["modifier_from_step"])}
            rows.append(row)
    if not rows:
        raise SystemExit("no episodes found")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} episodes -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
