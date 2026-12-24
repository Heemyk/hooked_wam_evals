"""Franka Panda forward kinematics (numpy), for metrics on planned action chunks without the sim.

Modified DH parameters from Franka's documentation (Craig convention): for joint i,
T_i = RotX(alpha_{i-1}) TransX(a_{i-1}) RotZ(q_i) TransZ(d_i). Positions are in the robot base
frame (panda_link0), which is the env frame the recorded states use (the robot sits at the env
origin). Matches the sim's panda_link8 poses exactly (validation episodes, 2026-12-23).
"""

from __future__ import annotations

import numpy as np

# (a_{i-1}, d_i, alpha_{i-1}) per joint, then the flange (link 8)
_DH = np.array([
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
])
_FLANGE_D = 0.107
# Fingertip point beyond the flange along its z axis: the gripper base sits just past the
# flange in the sim (panda_link8 -> base_link, measured 0.0182), and held objects 0.15 m past the base.
TCP_FROM_FLANGE = 0.0182 + 0.15


def _mdh(a: float, d: float, alpha: float, q: np.ndarray) -> np.ndarray:
    """Batched modified-DH transform, q (N,) -> (N, 4, 4)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cq, sq = np.cos(q), np.sin(q)
    T = np.zeros(q.shape + (4, 4))
    T[..., 0, 0], T[..., 0, 1], T[..., 0, 3] = cq, -sq, a
    T[..., 1, 0], T[..., 1, 1], T[..., 1, 2], T[..., 1, 3] = sq * ca, cq * ca, -sa, -sa * d
    T[..., 2, 0], T[..., 2, 1], T[..., 2, 2], T[..., 2, 3] = sq * sa, cq * sa, ca, ca * d
    T[..., 3, 3] = 1.0
    return T


def flange_pose(q: np.ndarray) -> np.ndarray:
    """Joint positions (..., 7) -> flange transforms (..., 4, 4) in the base frame."""
    q = np.asarray(q, np.float64)
    shape = q.shape[:-1]
    q = q.reshape(-1, 7)
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for i, (a, d, alpha) in enumerate(_DH):
        T = T @ _mdh(a, d, alpha, q[:, i])
    T = T @ _mdh(0.0, _FLANGE_D, 0.0, np.zeros(len(q)))
    return T.reshape(shape + (4, 4))


def tcp_position(q: np.ndarray) -> np.ndarray:
    """Joint positions (..., 7) -> fingertip point (..., 3) in the base frame."""
    T = flange_pose(q)
    return T[..., :3, 3] + TCP_FROM_FLANGE * T[..., :3, 2]
