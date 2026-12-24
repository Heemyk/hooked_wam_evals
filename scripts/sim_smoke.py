"""Sim-only smoke test: launch a DROID scene headless, hold the arm still for 30 steps,
save one frame per camera and print object poses. No policy server needed.

  OMNI_KIT_ACCEPT_EULA=YES python scripts/sim_smoke.py --scene 1
"""

import time
from pathlib import Path

import tyro

from sim_evals.isaac_app import isaac_app


def main(scene: int = 1, out_dir: Path = Path(".")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with isaac_app():
        print(f"SMOKE app up {time.time() - t0:.0f}s", flush=True)
        smoke(scene, out_dir, t0)
        print("SMOKE OK", flush=True)  # inside: app.close() on exit ends the process


def smoke(scene: int, out_dir: Path, t0: float) -> None:
    # Isaac-dependent imports: only valid once the app is up

    import gymnasium as gym
    import mediapy
    import numpy as np
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import sim_evals.environments  # noqa: F401
    from sim_evals.sim_state import capture_state, state_names

    cfg = parse_env_cfg("DROID", device="cuda:0", num_envs=1, use_fabric=True)
    cfg.set_scene(scene)
    env = gym.make("DROID", cfg=cfg)
    obs, _ = env.reset()
    obs, _ = env.reset()
    print(f"SMOKE env up {time.time() - t0:.0f}s", flush=True)
    print("SMOKE names", state_names(env), flush=True)

    q = obs["policy"]["arm_joint_pos"].cpu().numpy().reshape(-1)
    a = torch.tensor(np.concatenate([q, [0.0]]), dtype=torch.float32)[None]
    t1 = time.time()
    for _ in range(30):
        obs, *_ = env.step(a)
    dt = time.time() - t1
    print(f"SMOKE 30 steps {dt:.2f}s ({30 / dt:.1f} steps/s)", flush=True)
    for k in ["external_cam", "external_cam_2", "wrist_cam"]:
        img = obs["policy"][k][0].cpu().numpy()
        mediapy.write_image(out_dir / f"smoke_{k}.png", img)
        print("SMOKE", k, img.shape, img.dtype, round(float(img.mean()), 1), flush=True)
    s = capture_state(env)
    print("SMOKE objects", s["object_pos"].round(3).tolist(), flush=True)
    # World AABBs next to the root positions: the success check needs receptacle rim heights,
    # and each mesh's root sits at a different height relative to its geometry.
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom

    scene = env.unwrapped.scene
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for name, obj in scene.rigid_objects.items():
        regex = obj.cfg.prim_path.replace("{ENV_REGEX_NS}", scene.env_regex_ns)
        prim = sim_utils.find_first_matching_prim(regex, scene.stage)
        if prim is None:
            print("SMOKE bbox", name, "no prim matches", regex, flush=True)
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = [round(float(v), 3) for v in box.GetMin()], [round(float(v), 3) for v in box.GetMax()]
        root = obj.data.root_pos_w.torch[0].cpu().numpy().round(3).tolist()
        print("SMOKE bbox", name, "root", root, "min", lo, "max", hi, flush=True)
    env.close()


if __name__ == "__main__":
    tyro.cli(main)
