"""Does the renderer give the same pixels for the same scene state? (sim only, no policy)

Resets one scene several times, holds the arm still for a few steps, and compares the camera
images between resets, first with the default render settings and then with temporal and
learned image filters off (antialiasing / DLSS / DL denoiser). Prints SMOKE-style lines.

  python scripts/render_determinism.py --scene 1 --repeats 4
"""

import time

import tyro

from sim_evals.isaac_app import isaac_app

# Kit settings for a deterministic-leaning real-time render: no temporal antialiasing or DLSS
# (they blend previous frames), no learned denoiser.
DETERMINISTIC = {
    "/rtx/post/aa/op": 0,  # 0 = no antialiasing (1 TAA, 2 FXAA, 3 DLSS, 4 DLAA)
    "/rtx/post/dlss/execMode": 0,
    "/rtx-transient/dldenoiser/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
}


def main(scene: int = 1, repeats: int = 4, settle_steps: int = 5) -> None:
    with isaac_app():
        run(scene, repeats, settle_steps)
        print("RENDER OK", flush=True)


def run(scene: int, repeats: int, settle_steps: int) -> None:
    import carb
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    import sim_evals.environments  # noqa: F401

    cfg = parse_env_cfg("DROID", device="cuda:0", num_envs=1, use_fabric=True)
    cfg.set_scene(scene)
    env = gym.make("DROID", cfg=cfg)
    settings = carb.settings.get_settings()
    print("RENDER defaults", {k: settings.get(k) for k in DETERMINISTIC}, flush=True)

    def capture() -> dict:
        torch.manual_seed(0)
        np.random.seed(0)
        obs, _ = env.reset()
        q = obs["policy"]["arm_joint_pos"].cpu().numpy().reshape(-1)
        a = torch.tensor(np.concatenate([q, [0.0]]), dtype=torch.float32)[None]
        for _ in range(settle_steps):
            obs, *_ = env.step(a)
        return {k: obs["policy"][k][0].cpu().numpy().astype(np.int16)
                for k in ("external_cam", "external_cam_2", "wrist_cam")}

    def compare(label: str) -> None:
        t0 = time.time()
        shots = [capture() for _ in range(repeats)]
        for k in shots[0]:
            d = [np.abs(s[k] - shots[0][k]) for s in shots[1:]]
            print(f"RENDER {label} {k}: mean|d| {np.mean([x.mean() for x in d]):.3f}  max|d| "
                  f"{max(int(x.max()) for x in d)}  identical {sum(int(x.max() == 0) for x in d)}/{len(d)}",
                  flush=True)
        print(f"RENDER {label} took {time.time() - t0:.0f}s", flush=True)

    env.reset()
    compare("default")
    for k, v in DETERMINISTIC.items():
        settings.set(k, v)
    env.reset()
    compare("filters-off")
    env.close()


if __name__ == "__main__":
    tyro.cli(main)
