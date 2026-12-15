"""Ground-truth behaviour features Phi(tau) from recorded simulator state.

Pure numpy; runs anywhere (no Isaac). Body names are matched by substring and
the chosen names are returned so they can be checked. Validate every feature
against hand-inspected videos before using it (proposal week 4).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tasks import SCENES, find_object

DT = 1.0 / 15.0
EE_BODY_KEYS = ("robotiq_85_base_link", "base_link", "panda_hand", "panda_link8")
ELBOW_BODY_KEYS = ("panda_link4",)


def _pick(names: list[str], keys: tuple[str, ...]) -> int:
    """First body matching the first key that matches anything (keys in priority order)."""
    for k in keys:
        try:
            return find_object(names, k)
        except KeyError:
            continue
    raise KeyError(f"none of {keys} in {names}")


def _deriv(x: np.ndarray, n: int) -> np.ndarray:
    for _ in range(n):
        x = np.diff(x, axis=0) / DT
    return x


Features = dict[str, float | int | str | bool]


def episode_features(ep_dir: Path, segment_start: int) -> Features:
    """Features over steps [segment_start, end). Pass meta's ``modifier_from_step`` to measure
    only the steered segment of a mid-episode steer (it is 0 for unsteered episodes)."""
    meta = json.loads((ep_dir / "meta.json").read_text())
    s = np.load(ep_dir / "steps.npz")
    names = meta["names"]
    ee_i = _pick(names["body_names"], EE_BODY_KEYS)
    el_i = _pick(names["body_names"], ELBOW_BODY_KEYS)
    start = segment_start
    ee = s["body_pos"][start:, ee_i]
    elbow = s["body_pos"][start:, el_i]
    obj = s["object_pos"][start:]
    grip = s["action"][start:, -1]

    speed = np.linalg.norm(_deriv(ee, 1), axis=-1)
    jerk = _deriv(ee, 3)
    f: Features = {
        "ee_body": names["body_names"][ee_i],
        "elbow_body": names["body_names"][el_i],
        "segment_start": int(start),
        "n_steps": int(len(ee)),
        "ee_speed_mean": float(speed.mean()) if len(speed) else np.nan,
        "ee_speed_p95": float(np.percentile(speed, 95)) if len(speed) else np.nan,
        "ee_path_length": float(np.linalg.norm(np.diff(ee, axis=0), axis=-1).sum()),
        "jerk_sq_integral": float((np.linalg.norm(jerk, axis=-1) ** 2).sum() * DT) if len(jerk) else np.nan,
        "elbow_height_mean": float(elbow[:, 2].mean()),
        "ee_height_mean": float(ee[:, 2].mean()),
    }

    spec = SCENES[meta["scene"]]
    onames = names["object_names"]
    for i, on in enumerate(onames):
        f[f"min_dist_{on}"] = float(np.linalg.norm(ee - obj[:, i], axis=-1).min())
    si = find_object(onames, spec.source)
    # approach direction over the last 10 cm before the first gripper close
    closes = np.flatnonzero(grip > 0.5)
    t_close = int(closes[0]) if len(closes) else len(ee) - 1
    rel = ee[: t_close + 1] - obj[: t_close + 1, si]
    d = np.linalg.norm(rel, axis=-1)
    win = (d < 0.10) & (d > 0.01)
    # NaN (not None) for undefined features keeps every CSV column numeric
    f["time_to_grasp_s"] = float(t_close * DT) if len(closes) else np.nan
    v = rel[win].mean(0) if win.any() else np.full(3, np.nan)
    f["approach_azimuth_rad"] = float(np.arctan2(v[1], v[0]))
    f["approach_elevation_rad"] = float(np.arctan2(v[2], np.linalg.norm(v[:2])))
    f["speed_at_contact"] = float(speed[min(t_close, len(speed) - 1)]) if win.any() and len(speed) else np.nan
    f["success"] = bool(meta["success"]["success"])
    return f
