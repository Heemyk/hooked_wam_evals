"""Privileged simulator state for ground-truth behaviour features.

Positions are in the env frame (env origin subtracted). Call only once the Isaac Sim app
is up (the env object itself requires it; this module imports nothing from Isaac).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

if TYPE_CHECKING:
    import gymnasium as gym


class StateNames(TypedDict):
    joint_names: list[str]
    body_names: list[str]
    object_names: list[str]  # order matches the object axis of SimState arrays


class SimState(TypedDict):
    joint_pos: np.ndarray  # (J,)
    joint_vel: np.ndarray  # (J,)
    body_pos: np.ndarray  # (B, 3)
    body_quat: np.ndarray  # (B, 4) wxyz
    object_pos: np.ndarray  # (O, 3)
    object_quat: np.ndarray  # (O, 4) wxyz


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


def _wxyz(q: torch.Tensor) -> torch.Tensor:
    """Isaac Lab >= 3.0 returns xyzw; recordings keep wxyz, as before the upgrade."""
    return q[..., [3, 0, 1, 2]]


def state_names(env: gym.Env) -> StateNames:
    scene = env.unwrapped.scene
    robot = scene["robot"]
    return StateNames(
        joint_names=list(robot.data.joint_names),
        body_names=list(robot.data.body_names),
        object_names=list(scene.rigid_objects.keys()),
    )


def capture_state(env: gym.Env) -> SimState:
    scene = env.unwrapped.scene
    origin = scene.env_origins[0]
    d = scene["robot"].data  # data fields are ProxyArrays: .torch gives the tensor view
    objs = list(scene.rigid_objects.values())
    return SimState(
        joint_pos=_np(d.joint_pos.torch[0]),
        joint_vel=_np(d.joint_vel.torch[0]),
        body_pos=_np(d.body_pos_w.torch[0] - origin),
        body_quat=_np(_wxyz(d.body_quat_w.torch[0])),
        # reshape keeps the (O, 3)/(O, 4) shape when a scene has no rigid objects
        object_pos=np.array([_np(o.data.root_pos_w.torch[0] - origin) for o in objs], np.float32).reshape(-1, 3),
        object_quat=np.array([_np(_wxyz(o.data.root_quat_w.torch[0])) for o in objs], np.float32).reshape(-1, 4),
    )
