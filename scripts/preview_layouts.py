"""Render randomised layouts and check them before running episodes on them.

For each layout of one scene: reset with that placement, hold the arm still for 30 steps (2 s),
then check the objects settled where they were put (no fall, no tip-over, no collision push),
and save the three camera views the policy would see at step 0. One contact sheet per scene,
rows = layouts, columns = exterior 1, exterior 2, wrist; plus layouts.json with the checks.

  python scripts/preview_layouts.py --scene 1 --layouts 0 1 2 3 4 5 6 7 8 --out-dir runs/layouts
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import tyro

from sim_evals.isaac_app import isaac_app

MOVED_TOL_M = 0.03  # settled more than this from where it was placed (pushed, rolled or fell)
TABLE_Z_MIN = 0.02  # below this the object fell off the table


def main(scene: int, layouts: list[int], out_dir: Path, device: str = "cuda:0") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with isaac_app(True, device):
        run(scene, layouts, out_dir, device)
        print(f"LAYOUT done in {time.time() - t0:.0f}s", flush=True)


def run(scene: int, layouts: list[int], out_dir: Path, device: str) -> None:
    import mediapy
    import numpy as np
    import torch

    from sim_evals.policies.base import sim_obs_to_numpy
    from sim_evals.rollout import make_env, set_layout
    from sim_evals.sim_state import capture_state, state_names
    from sim_evals.tasks import SCENES, find_object, sample_layout

    env = make_env(scene, device)
    names = state_names(env)
    print("LAYOUT objects", names["object_names"], flush=True)
    print_bboxes(env)
    spec = SCENES[scene]
    objs = names["object_names"]
    si, ti = find_object(objs, spec.source), find_object(objs, spec.target)
    rows, report = [], []
    for k in layouts:
        lay = sample_layout(scene, k)
        set_layout(env, names, scene, lay)
        obs, _ = env.reset()
        first = sim_obs_to_numpy(obs)
        s0 = capture_state(env)
        q = first["joint_position"].reshape(-1)
        a = torch.tensor(np.concatenate([q, [0.0]]), dtype=torch.float32)[None]
        for _ in range(30):
            obs, *_ = env.step(a)
        s1 = capture_state(env)
        want = {si: lay.source_xy if lay else s0["object_pos"][si, :2],
                ti: lay.target_xy if lay else s0["object_pos"][ti, :2]}
        moved = {objs[i]: float(np.linalg.norm(s1["object_pos"][i, :2] - np.asarray(w))) for i, w in want.items()}
        z = {objs[i]: float(s1["object_pos"][i, 2]) for i in want}
        tilt = {}  # change in the object's up axis from step 0 to settled (deg): tipped over?
        for i in want:
            def up(qw):
                w, x, y, zq = qw
                return np.array([2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y)])
            c = float(np.clip(up(s0["object_quat"][i]) @ up(s1["object_quat"][i]), -1, 1))
            tilt[objs[i]] = float(np.degrees(np.arccos(c)))
        ok = all(m < MOVED_TOL_M for m in moved.values()) and all(v > TABLE_Z_MIN for v in z.values()) \
            and all(t < 30 for t in tilt.values())
        rec = {"layout": k, "ok": ok, "placement": lay.__dict__ if lay else None, "moved_m": moved,
               "settled_z_m": z, "tilt_deg": tilt}
        report.append(rec)
        print("LAYOUT", json.dumps(rec), flush=True)
        small = [im[::4, ::4] for im in (first["ext1"], first["ext2"], first["wrist"])]
        row = np.concatenate(small, axis=1)
        if not ok:
            row[:12] = [255, 0, 0]  # red bar = failed check
        rows.append(row)
    mediapy.write_image(out_dir / f"scene{scene}_layouts.png", np.concatenate(rows, axis=0))
    (out_dir / f"scene{scene}_layouts.json").write_text(json.dumps(report, indent=1))
    env.close()


def print_bboxes(env) -> None:
    """World AABB of every rigid object next to its root position (SceneSpec geometry)."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom

    scene = env.unwrapped.scene
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for name, obj in scene.rigid_objects.items():
        regex = obj.cfg.prim_path.replace("{ENV_REGEX_NS}", scene.env_regex_ns)
        prim = sim_utils.find_first_matching_prim(regex, scene.stage)
        if prim is None:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = [round(float(v), 4) for v in box.GetMin()], [round(float(v), 4) for v in box.GetMax()]
        root = obj.data.root_pos_w.torch[0].cpu().numpy().round(4).tolist()
        print("LAYOUT bbox", name, "root", root, "min", lo, "max", hi, flush=True)


if __name__ == "__main__":
    tyro.cli(main)
