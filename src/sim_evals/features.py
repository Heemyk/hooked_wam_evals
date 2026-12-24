"""Ground-truth behaviour features from recorded simulator state, one dict per episode.

Pure numpy; runs anywhere (no Isaac). Each manner modifier has a metric built to move with it
(tasks.MODIFIERS[...].metric), defined on task phases found from the executed gripper command:

  approach   step 0 -> first gripper close (grasp)
  transport  grasp -> first gripper open after it (release)

Metrics (SI units; NaN when a phase never happens, so CSV columns stay numeric):

  Lift height ("lifting it high" / "keeping it low")
    grasp_attempts       times the gripper closed (missed grasps are reopened and retried)
    lift_peak_obj_dz     highest the object rises during transport, above its height at grasp
                         (transport = the gripper-closed interval in which the object rises most)
    lift_mean_obj_dz     mean object height during transport, above its height at grasp
    lift_peak_ee_dz      highest the gripper rises during transport, above its height at grasp
  Approach side ("from the left" / "from the right"), on the tool centre point (between the fingers)
    approach_lateral_dev_m   mean deviation of the gripper's path from the straight line
                             (start -> object) during approach, its robot-frame y component:
                             + = towards the robot's left (fixed frame, so layouts don't flip it)
    approach_lateral_peak_m  the deviation of largest size, same component
    approach_baseline_m, approach_travel_deg   length and heading of that straight line (robot
                             frame); approach_baseline_short when it is under 10 cm, where the
                             lateral metrics mean little. Along y (|heading| near 90 deg) the
                             deviation lies along x and the y component is ~0 by construction.
    approach_side_m          over the last 10 cm before grasp: which side of the object the gripper
                             comes from, robot-frame y (+ = from the robot's left)
    approach_azimuth_rad, approach_elevation_rad   direction of that final approach (robot frame)
  Speed ("slowly" / "quickly")
    cmd_joint_step_mean  mean size of the commanded joint step per control tick (rad); the arm
                         tracks commanded joint positions, so the model sets speed by how far
                         apart it places consecutive waypoints
    ee_speed_mean, ee_speed_p95, time_to_grasp_s, time_to_release_s (whole episode)
    ee_speed_active_mean, cmd_joint_step_active_mean   from the start to the carry release (or the
                         end): idle time after release doesn't dilute them
  Placement side ("place it from the left")
    place_approach_from_left, place_approach_from_far   where the object enters the 10 cm zone
                         around the receptacle: mean robot-frame offset over the first 5 steps of
                         its first entry (+ = from the robot's left / far side)
  Success (tasks.score_trajectory): success = the placement held 1 s at some point;
    success_final = it holds on the last state; first_success_step (episode step) and
    first_success_step_rel (from segment_start)
  General: ee_path_length, jerk_sq_integral, elbow_height_mean, success fields (tasks.score_trajectory)

Validate every metric against videos before relying on it (the dashboard shows both together).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tasks import SCENES, find_object, score_trajectory

DT = 1.0 / 15.0
EE_BODY_KEYS = ("robotiq_85_base_link", "base_link", "panda_hand", "panda_link8")
ELBOW_BODY_KEYS = ("panda_link4",)
# Tool centre point: the gripper links' frame origins all sit at the gripper base, so the TCP is
# found from the base pose. Held objects sit 0.15-0.17 m along the base's +x axis, ~0 sideways
# (validation episodes, 2026-12-23), so TCP = base + 0.15 m along its x axis.
TCP_OFFSET_X = 0.15


def _y_axis(q_wxyz: np.ndarray) -> np.ndarray:
    """Second column of the rotation matrix of each wxyz quaternion."""
    w, x, y, z = np.moveaxis(q_wxyz, -1, 0)
    return np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1)


def _yaw(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q_wxyz, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(a: np.ndarray) -> np.ndarray:
    """Angles to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _x_axis(q_wxyz: np.ndarray) -> np.ndarray:
    """First column of the rotation matrix of each wxyz quaternion, (..., 4) -> (..., 3)."""
    w, x, y, z = np.moveaxis(q_wxyz, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1)
FINAL_APPROACH_M = 0.10
PLACE_ENTRY_STEPS = 5  # 1/3 s: where the object enters the zone around the receptacle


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
NAN = float("nan")


def phases(grip_cmd: np.ndarray) -> tuple[int | None, int | None]:
    """(grasp, release) step indices from the executed gripper command (1 = close)."""
    closes = np.flatnonzero(grip_cmd > 0.5)
    if not len(closes):
        return None, None
    g = int(closes[0])
    opens = np.flatnonzero(grip_cmd[g:] < 0.5)
    return g, (g + int(opens[0]) if len(opens) else None)


def closed_intervals(grip_cmd: np.ndarray) -> list[tuple[int, int | None]]:
    """Every (close, open) pair of the executed gripper command; open is None if never reopened."""
    c = (grip_cmd > 0.5).astype(int)
    on = np.flatnonzero(np.diff(np.r_[0, c]) == 1)
    off = np.flatnonzero(np.diff(np.r_[c, 0]) == -1) + 1
    return [(int(a), int(b) if b < len(c) else None) for a, b in zip(on, off)]


def carry_phase(grip_cmd: np.ndarray, obj_z: np.ndarray) -> tuple[int | None, int | None, int]:
    """(grasp, release, attempts) for the carry: the closed interval in which the object rises
    most (missed grasps that were reopened don't count). If it never rises 1 cm, the last one."""
    iv = closed_intervals(grip_cmd)
    if not iv:
        return None, None, 0
    rise = [obj_z[a:(b if b is not None else len(obj_z))].max() - obj_z[a] for a, b in iv]
    k = int(np.argmax(rise)) if max(rise) > 0.01 else len(iv) - 1
    return iv[k][0], iv[k][1], len(iv)


def episode_features(ep_dir: Path, segment_start: int = 0) -> Features:
    """Features over steps [segment_start, end). Pass meta's ``modifier_from_step`` to measure
    only the steered segment of a mid-episode steer (it is 0 for unsteered episodes)."""
    meta = json.loads((ep_dir / "meta.json").read_text())
    s = np.load(ep_dir / "steps.npz")
    names = meta["names"]
    spec = SCENES[meta["scene"]]
    ee_i = _pick(names["body_names"], EE_BODY_KEYS)
    el_i = _pick(names["body_names"], ELBOW_BODY_KEYS)
    fin_i = find_object(names["joint_names"], "finger_joint")
    onames = names["object_names"]
    si, ti = find_object(onames, spec.source), find_object(onames, spec.target)

    st = segment_start
    ee = s["body_pos"][st:, ee_i]  # gripper base (~15 cm above the fingertips): heights, speed
    tcp = ee + TCP_OFFSET_X * _x_axis(s["body_quat"][st:, ee_i])  # between the fingertips
    elbow = s["body_pos"][st:, el_i]
    obj = s["object_pos"][st:]
    act = s["action"][st:]
    src = obj[:, si]

    speed = np.linalg.norm(_deriv(ee, 1), axis=-1)
    jerk = _deriv(ee, 3)
    f: Features = {
        "ee_body": names["body_names"][ee_i],
        "segment_start": int(st),
        "n_steps": int(len(ee)),
        # receptacle yaw per step: the layout's yaw plus however far it has been turned since
        **score_trajectory(spec, onames, s["object_pos"], s["joint_pos"][:, fin_i],
                           (meta.get("layout") or {}).get("target_yaw", 0.0)
                           + _wrap(_yaw(s["object_quat"][:, ti]) - _yaw(s["object_quat"][0, ti]))),
        "cmd_joint_step_mean": float(np.linalg.norm(np.diff(act[:, :7], axis=0), axis=-1).mean()),
        "ee_speed_mean": float(speed.mean()) if len(speed) else NAN,
        "ee_speed_p95": float(np.percentile(speed, 95)) if len(speed) else NAN,
        "ee_path_length": float(np.linalg.norm(np.diff(ee, axis=0), axis=-1).sum()),
        "jerk_sq_integral": float((np.linalg.norm(jerk, axis=-1) ** 2).sum() * DT) if len(jerk) else NAN,
        "elbow_height_mean": float(elbow[:, 2].mean()),
        "ee_height_mean": float(ee[:, 2].mean()),
        "min_dist_tcp_source": float(np.linalg.norm(tcp - src, axis=-1).min()),
        "min_dist_tcp_target": float(np.linalg.norm(tcp - obj[:, ti], axis=-1).min()),
    }
    f["first_success_step_rel"] = int(f["first_success_step"]) - st if f["first_success_step"] >= 0 else -1
    f["time_to_success_s"] = f["first_success_step_rel"] * DT if f["first_success_step"] >= 0 else NAN
    f["target_yaw_drift_deg"] = float(np.degrees(np.abs(
        _wrap(_yaw(s["object_quat"][st:, ti]) - _yaw(s["object_quat"][st, ti]))).max()))

    # Final object position relative to the target centre (robot base frame: +x forward, +y left)
    f["place_offset_x_m"] = float(src[-1, 0] - obj[-1, ti, 0])
    f["place_offset_y_m"] = float(src[-1, 1] - obj[-1, ti, 1])
    # Start geometry (differs between layouts; analyses pair on the layout, see results.py)
    f["start_source_x_m"], f["start_source_y_m"] = float(src[0, 0]), float(src[0, 1])
    f["start_target_x_m"], f["start_target_y_m"] = float(obj[0, ti, 0]), float(obj[0, ti, 1])
    f["source_left_of_target"] = bool(src[0, 1] > obj[0, ti, 1])

    g, r, attempts = carry_phase(act[:, -1], src[:, 2])
    f["grasp_attempts"] = attempts
    f["time_to_grasp_s"] = g * DT if g is not None else NAN
    f["time_to_release_s"] = r * DT if r is not None else NAN
    a_end = r if r is not None else len(ee) - 1  # active: start -> carry release
    f["ee_speed_active_mean"] = float(speed[: a_end + 1].mean()) if a_end > 0 else NAN
    f["cmd_joint_step_active_mean"] = (float(np.linalg.norm(np.diff(act[: a_end + 1, :7], axis=0), axis=-1).mean())
                                       if a_end > 0 else NAN)

    # Lift height over transport (to the end if never released)
    if g is not None:
        end = r if r is not None else len(src)
        seg = slice(g, max(end, g + 1))
        f["lift_peak_obj_dz"] = float(src[seg, 2].max() - src[g, 2])
        f["lift_mean_obj_dz"] = float(src[seg, 2].mean() - src[g, 2])
        f["lift_peak_ee_dz"] = float(ee[seg, 2].max() - ee[g, 2])
    else:
        f["lift_peak_obj_dz"] = f["lift_mean_obj_dz"] = f["lift_peak_ee_dz"] = NAN

    # Placement approach: which side of the receptacle the object comes from, from where it enters
    # the 10 cm zone (first 5 steps of the first entry; hovering and lowering afterwards don't
    # count), robot frame (+y = left, +x = far side).
    if g is not None:
        end = r if r is not None else len(src)
        rel = src[g:end, :2] - obj[g:end, ti, :2]
        d = np.linalg.norm(rel, axis=-1)
        win = d < FINAL_APPROACH_M
        if win.any():
            first = int(np.flatnonzero(win)[0])  # entry into the 10 cm zone
            run = first + int(np.argmin(np.append(win[first:], False)))  # end of that first stay
            seg = rel[first:min(run, first + PLACE_ENTRY_STEPS)]
            f["place_approach_from_left"] = float(seg[:, 1].mean())
            f["place_approach_from_far"] = float(seg[:, 0].mean())
        else:
            f["place_approach_from_left"] = f["place_approach_from_far"] = NAN
    else:
        f["place_approach_from_left"] = f["place_approach_from_far"] = NAN

    # Grasp pose at the carry grasp. The gripper base's +x axis points from the gripper towards
    # the fingertips (the approach direction); its +y axis is the finger-closing axis.
    if g is not None:
        q = s["body_quat"][st + g, ee_i]
        ax, fy = _x_axis(q), _y_axis(q)
        f["grasp_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-ax[2], -1, 1))))
        f["grasp_from_left"] = float(-ax[1])  # pointing towards -y = coming in from the robot's left
        f["grasp_from_front"] = float(ax[0])  # pointing away from the robot = reaching over from its side
        fyaw = float(np.arctan2(fy[1], fy[0]))
        f["grasp_finger_yaw_rad"] = fyaw  # robot frame; mod pi (the two fingers are symmetric)
        f["grasp_fingers_along_x"] = float(abs(np.cos(fyaw)))  # 1 = front/back faces, 0 = left/right
        oyaw = float(_yaw(s["object_quat"][st + g, si]))
        f["grasp_finger_vs_object_yaw_rad"] = float((fyaw - oyaw + np.pi / 2) % np.pi - np.pi / 2)
    else:
        for k in ("grasp_tilt_deg", "grasp_from_left", "grasp_from_front", "grasp_finger_yaw_rad", "grasp_fingers_along_x",
                  "grasp_finger_vs_object_yaw_rad"):
            f[k] = NAN

    # Approach side: deviation from the straight line start -> object, robot-frame y (+ = left).
    # (Left of the direction of travel flipped sign with backward baselines in random layouts.)
    t_end = g if g is not None else len(tcp) - 1
    p0, goal = tcp[0, :2], src[0, :2]
    u = goal - p0
    base_len = float(np.linalg.norm(u))
    f["approach_baseline_m"] = base_len
    f["approach_travel_deg"] = float(np.degrees(np.arctan2(u[1], u[0])))
    f["approach_baseline_short"] = bool(base_len < 0.10)
    if base_len > 1e-6 and t_end > 0:
        u = u / base_len
        p = tcp[: t_end + 1, :2] - p0
        dev = (p - np.outer(p @ u, u))[:, 1]  # perpendicular deviation, its y component
        f["approach_lateral_dev_m"] = float(dev.mean())
        f["approach_lateral_peak_m"] = float(dev[np.argmax(np.abs(dev))])
        rel = tcp[: t_end + 1] - src[: t_end + 1]
        d = np.linalg.norm(rel, axis=-1)
        win = (d < FINAL_APPROACH_M) & (d > 0.01)
        if win.any():
            v = rel[win].mean(0)
            f["approach_side_m"] = float(v[1])
            f["approach_azimuth_rad"] = float(np.arctan2(v[1], v[0]))
            f["approach_elevation_rad"] = float(np.arctan2(v[2], np.linalg.norm(v[:2])))
        else:
            f["approach_side_m"] = f["approach_azimuth_rad"] = f["approach_elevation_rad"] = NAN
    else:
        for k in ("approach_lateral_dev_m", "approach_lateral_peak_m", "approach_side_m",
                  "approach_azimuth_rad", "approach_elevation_rad"):
            f[k] = NAN
    return f


def write_features(ep_dir: Path) -> Features:
    """Compute an episode's features and save them as features.json next to it."""
    meta = json.loads((ep_dir / "meta.json").read_text())
    f = episode_features(ep_dir, segment_start=meta.get("modifier_from_step", 0))
    (ep_dir / "features.json").write_text(json.dumps(f, indent=1, default=float))
    return f
