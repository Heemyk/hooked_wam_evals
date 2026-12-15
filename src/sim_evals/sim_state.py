"""Privileged simulator state for ground-truth behaviour features.

Positions are in the env frame (env origin subtracted). Must be imported after
the Isaac Sim app is launched.
"""

from __future__ import annotations

import numpy as np


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


def state_names(env) -> dict[str, list[str]]:
    scene = env.unwrapped.scene
    robot = scene["robot"]
    return {
        "joint_names": list(robot.data.joint_names),
        "body_names": list(robot.data.body_names),
        "object_names": list(scene.rigid_objects.keys()),
    }


def capture_state(env) -> dict[str, np.ndarray]:
    scene = env.unwrapped.scene
    origin = scene.env_origins[0]
    d = scene["robot"].data
    out = {
        "joint_pos": _np(d.joint_pos[0]),
        "joint_vel": _np(d.joint_vel[0]),
        "body_pos": _np(d.body_pos_w[0] - origin),
        "body_quat": _np(d.body_quat_w[0]),  # wxyz
    }
    objs = list(scene.rigid_objects.values())
    if objs:
        out["object_pos"] = np.stack([_np(o.data.root_pos_w[0] - origin) for o in objs])
        out["object_quat"] = np.stack([_np(o.data.root_quat_w[0]) for o in objs])
    else:
        out["object_pos"] = np.zeros((0, 3), np.float32)
        out["object_quat"] = np.zeros((0, 4), np.float32)
    return out
