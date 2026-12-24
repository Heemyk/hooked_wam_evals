"""Scenes, instructions, manner modifiers and the placement (success) check.

Instructions follow DreamZero's reference sim client wording.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

SceneId = int  # a key of SCENES: 1-3 = DROID-sim-environments scenes, 101+ = RoboLab ports


@dataclass(frozen=True)
class SceneSpec:
    """A scene's task, plus the object geometry the placement check needs.

    Offsets are relative to each rigid body's root position (what the sim reports), measured from
    the USD bounding boxes at the authored pose (scripts/sim_smoke.py prints them; Kempner job
    4555507, 2026-12-23). Every object settles with its bottom at the table, z ~= 0.045 m, which
    cross-checks the offsets.
    """

    scene_id: SceneId
    instruction: str
    source: str  # object to move (substring of rigid-body prim name)
    target: str  # receptacle
    source_bottom: float  # source's lowest point minus its root z (m)
    source_half_height: float  # half the source's height (m): its centre is bottom + this
    target_rim: float  # receptacle's rim minus its root z (m)
    target_half_xy: tuple[float, float]  # inner half-extents of the opening around the root (m)
    # "in": inside the receptacle's opening, below its rim. "on": resting on the reference's top
    # (target_rim = its top). "left_of"/"right_of"/"front_of"/"behind": released on the table in a
    # 45-degree cone on that side of the reference, robot frame (RoboLab's object_left_of etc.).
    relation: str = "in"
    usd: str | None = None  # RoboLab scene (assets/robolab/assets/scenes/<usd>.usda); None = scene<id>.usd


SCENES: dict[SceneId, SceneSpec] = {
    # rubiks cube 5.7 cm; bowl 16 cm across, 5.5 cm tall
    1: SceneSpec(1, "put the cube in the bowl", "cube", "bowl",
                 source_bottom=-0.028, source_half_height=0.028, target_rim=0.028, target_half_xy=(0.07, 0.07)),
    # potted meat can 5.9 cm tall; mug ~9 cm across (bbox includes the handle), 8.2 cm tall
    2: SceneSpec(2, "pick up the can and put it in the mug", "can", "mug",
                 source_bottom=-0.041, source_half_height=0.030, target_rim=0.041, target_half_xy=(0.04, 0.04)),
    # banana 20 cm long; KLT bin 30 x 20 cm, 15 cm tall (prim small_KLT_visual_collision)
    3: SceneSpec(3, "put the banana in the bin", "banana", "klt",
                 source_bottom=-0.020, source_half_height=0.020, target_rim=0.074, target_half_xy=(0.136, 0.086)),
}

# RoboLab-120 ports (NVlabs/RoboLab, Apache-2.0, commit 364f1b8): same DROID robot, cameras and
# light as ours; instructions are RoboLab's "default" wording. Geometry is provisional until the
# preview job measures each object's bounding box (scripts/preview_layouts.py prints them).
_ROBOLAB = [
    (101, "banana_bowl", "Pick up the banana and place it in the bowl", "banana", "bowl", "in"),
    (102, "rubiks_cube_bowl", "Put the cube in the bowl", "rubiks_cube", "bowl", "in"),
    (103, "two_bin", "Put the mustard in the left bin", "mustard", "grey_bin_left", "in"),
    (104, "two_bin", "Put the mustard in the right bin", "mustard", "grey_bin_right", "in"),
    (105, "rubiks_cube_banana_bowl", "Put the rubiks cube to the left of the bowl", "rubiks_cube", "bowl", "left_of"),
    (106, "rubiks_cube_banana_bowl_mug_bin", "Put the rubiks cube to the right of the bowl", "rubiks_cube", "bowl", "right_of"),
    (107, "butter_raisin_box", "Pick up the butter box and place it on top of the raisin box", "butter", "raisin_box", "on"),
    (108, "bin_condiments", "Put the canned food in the grey bin", "canned_tuna", "grey_bin", "in"),
]
for _id, _usd, _ins, _src, _tgt, _rel in _ROBOLAB:
    SCENES[_id] = SceneSpec(_id, _ins, _src, _tgt, source_bottom=-0.03, source_half_height=0.03,
                            target_rim=0.04, target_half_xy=(0.07, 0.07), relation=_rel, usd=_usd)
# Scenes whose geometry above is a placeholder: their success fields carry geometry_provisional.
PROVISIONAL_GEOMETRY = {_id for _id, *_ in _ROBOLAB}


# --- Randomised layouts --------------------------------------------------------------------
# Layout 0 is the authored scene. Layout k >= 1 places the source and the receptacle at random
# (seeded by scene and k, so every condition and seed of a layout sees the same placement).
# Positions are in the env frame = robot base frame (+x forward, +y the robot's left); the robot
# reaches this box comfortably and both exterior cameras see it. Odd layouts put the source to the
# LEFT of the receptacle, even ones to the right, so the two sides are balanced (the authored
# scenes all have the source on the right). Yaw is a rotation about world z applied on top of the
# authored orientation.


@dataclass(frozen=True)
class LayoutRule:
    source_box: tuple[tuple[float, float], tuple[float, float]]  # ((x_lo, x_hi), (y_lo, y_hi))
    target_box: tuple[tuple[float, float], tuple[float, float]]
    min_sep: float  # centre-to-centre distance (m): no overlap even at the worst yaw
    max_sep: float
    target_yaw: float  # receptacle yaw is drawn from [-target_yaw, target_yaw] (rad)


WORKSPACE = ((0.33, 0.58), (-0.25, 0.25))
LAYOUT_RULES: dict[SceneId, LayoutRule] = {
    1: LayoutRule(WORKSPACE, WORKSPACE, 0.17, 0.42, 0.0),  # bowl: round
    2: LayoutRule(WORKSPACE, WORKSPACE, 0.14, 0.40, np.pi),  # mug: handle points anywhere
    3: LayoutRule(WORKSPACE, ((0.42, 0.55), (-0.20, 0.20)), 0.28, 0.45, 0.5),  # bin: big, so near centre
}


@dataclass(frozen=True)
class Layout:
    """Where the source and the receptacle start. Stored in meta.json as ``layout``."""

    index: int
    source_xy: tuple[float, float]
    source_yaw: float  # added to the authored yaw (rad)
    target_xy: tuple[float, float]
    target_yaw: float

    @property
    def source_left_of_target(self) -> bool:
        return self.source_xy[1] > self.target_xy[1]


def sample_layout(scene: SceneId, index: int) -> Layout | None:
    """The layout's placement; None for index 0 (the authored scene)."""
    if index == 0:
        return None
    rule = LAYOUT_RULES[scene]
    rng = np.random.default_rng([scene, index, 20261224])
    want_left = index % 2 == 1
    for _ in range(10_000):
        s = np.array([rng.uniform(*rule.source_box[0]), rng.uniform(*rule.source_box[1])])
        t = np.array([rng.uniform(*rule.target_box[0]), rng.uniform(*rule.target_box[1])])
        d = float(np.linalg.norm(s - t))
        if rule.min_sep <= d <= rule.max_sep and (s[1] > t[1]) == want_left:
            return Layout(index, (round(float(s[0]), 4), round(float(s[1]), 4)),
                          round(float(rng.uniform(-np.pi, np.pi)), 4),
                          (round(float(t[0]), 4), round(float(t[1]), 4)),
                          round(float(rng.uniform(-rule.target_yaw, rule.target_yaw)), 4))
    raise RuntimeError(f"no layout found for scene {scene} index {index}")


@dataclass(frozen=True)
class Modifier:
    """A manner modifier: the words appended to the instruction, its opposite (for sign tests:
    the two should move the metric in opposite directions), and the behaviour feature that
    should respond (features.episode_features key)."""

    text: str
    opposite: str | None
    metric: str
    # Where-edits rewrite the instruction instead of appending: replace the last occurrence of
    # replace[0] with replace[1] (e.g. " in the " -> " to the left of the "). text is then unused.
    replace: tuple[str, str] | None = None


# Keys are what sweeps name. Pairs are each other's opposite; `_alt` keys are second phrasings
# (the E4 screen tests whether an effect survives rewording). "neutral" lengthens the prompt
# without meaning anything: the control for "any prompt edit moves the model".
MODIFIERS: dict[str, Modifier] = {
    "lift_high": Modifier("lifting it high above the table", "keep_low", "lift_peak_obj_dz"),
    "keep_low": Modifier("keeping it low, close to the table", "lift_high", "lift_peak_obj_dz"),
    "lift_high_alt": Modifier("and raise it high in the air on the way", "keep_low_alt", "lift_peak_obj_dz"),
    "keep_low_alt": Modifier("and keep it close to the table on the way", "lift_high_alt", "lift_peak_obj_dz"),
    "from_left": Modifier("approaching from the left", "from_right", "approach_lateral_dev_m"),
    "from_right": Modifier("approaching from the right", "from_left", "approach_lateral_dev_m"),
    "from_left_alt": Modifier("reaching in from the left side", "from_right_alt", "approach_lateral_dev_m"),
    "from_right_alt": Modifier("reaching in from the right side", "from_left_alt", "approach_lateral_dev_m"),
    "slower": Modifier("slowly", "faster", "cmd_joint_step_mean"),
    "faster": Modifier("quickly", "slower", "cmd_joint_step_mean"),
    "neutral": Modifier("now", None, ""),
    "neutral2": Modifier("please", None, ""),
    # Grasp-pose edits (2026-12-24): the arm always ends in a top-down grasp, which locks the
    # final approach, so approach-side wording barely shows. These name the grasp itself.
    # Metrics: grasp_tilt_deg (0 = straight down, 90 = horizontal) and grasp_from_left (+ = the
    # gripper comes in from the robot's left).
    "grasp_side": Modifier("grasping it from the side", "grasp_top", "grasp_tilt_deg"),
    "grasp_top": Modifier("grasping it from the top", "grasp_side", "grasp_tilt_deg"),
    "grasp_left": Modifier("grasping it from its left side", "grasp_right", "grasp_from_left"),
    "grasp_right": Modifier("grasping it from its right side", "grasp_left", "grasp_from_left"),
    "grasp_left_alt": Modifier("picking it up by the left face", "grasp_right_alt", "grasp_from_left"),
    "grasp_right_alt": Modifier("picking it up by the right face", "grasp_left_alt", "grasp_from_left"),
    # Which faces the fingers close on. Baseline grasps already close along the robot's left-right
    # axis (validation episodes: finger yaw ~ 90 deg), so front/back is the informative edit.
    # Placement-stage edits (2026-12-24): every earlier manner modifier was about the pick; these
    # target the transport to the receptacle. Metric: place_approach_from_left (+ = the object
    # arrives from the receptacle's left, robot frame, over the last 10 cm before release).
    "place_from_left": Modifier("bringing it to the {target} from the left", "place_from_right", "place_approach_from_left"),
    "place_from_right": Modifier("bringing it to the {target} from the right", "place_from_left", "place_approach_from_left"),
    "grasp_frontback": Modifier("gripping it by its front and back faces", "grasp_leftright", "grasp_fingers_along_x"),
    "grasp_leftright": Modifier("gripping it by its left and right faces", "grasp_frontback", "grasp_fingers_along_x"),
    "gently": Modifier("gently", None, "ee_speed_mean"),
    # Where-edits (E5): change the goal location, so realised behaviour should change a lot.
    # "left" is the robot's left (+y in the robot base frame); metric: final object offset from the
    # target centre along +y.
    "place_left": Modifier("", "place_right", "place_offset_y_m", (" in the ", " to the left of the ")),
    "place_right": Modifier("", "place_left", "place_offset_y_m", (" in the ", " to the right of the ")),
}


def modifier_text(modifier: str) -> str:
    """Words for a modifier key; anything else is taken as free text."""
    return MODIFIERS[modifier].text if modifier in MODIFIERS else modifier


def compose_instruction(base: str, modifier: str | None, template: str = "{base} {modifier}") -> str:
    if not modifier:
        return base
    m = MODIFIERS.get(modifier)
    if m is not None and m.replace is not None:
        old, new = m.replace
        if old not in base:
            raise ValueError(f"where-edit {modifier!r} needs {old!r} in the instruction {base!r}")
        head, tail = base.rsplit(old, 1)
        return head + new + tail
    text = modifier_text(modifier)
    if "{target}" in text:  # the receptacle's name: the instruction's last word (bowl, mug, bin)
        text = text.replace("{target}", base.rstrip(".").rsplit(" ", 1)[-1])
    return template.format(base=base, modifier=text)


@dataclass(frozen=True)
class InstructionSchedule:
    """Instruction as a function of env step (supports mid-episode steers)."""

    segments: tuple[tuple[int, str], ...]  # sorted (from_step, text)

    @classmethod
    def build(cls, base: str, modifier: str | None, from_step: int, template: str) -> InstructionSchedule:
        if not modifier:
            return cls(((0, base),))
        steered = compose_instruction(base, modifier, template)
        if from_step <= 0:
            return cls(((0, steered),))
        return cls(((0, base), (from_step, steered)))

    def at(self, step: int) -> str:
        text = self.segments[0][1]
        for s, t in self.segments:
            if step >= s:
                text = t
        return text


def find_object(names: list[str], key: str) -> int:
    """Index of the first object whose name contains ``key`` (case-insensitive).

    Raises KeyError: a scene whose objects don't match its SceneSpec is a config bug.
    """
    key = key.lower()
    for i, n in enumerate(names):
        if key in n.lower():
            return i
    raise KeyError(f"no object matching {key!r} in {names}")


# The Robotiq 2F-85 finger_joint reads ~0 open and ~0.43 rad closed on these objects.
GRIPPER_OPEN_BELOW = 0.1
RIM_MARGIN = 0.005  # the source's bottom must be this far below the rim (m)
HOLD_STEPS = 15  # the placement must hold this long (1 s at 15 Hz) to count


@dataclass(frozen=True)
class SuccessCheck:
    """Placement check on one state. `success` = released, inside the opening, bottom below the
    rim; `success_strict` also needs the source's centre below the rim (fully in)."""

    success: bool
    success_strict: bool
    released: bool
    in_footprint: bool
    depth: float  # rim height minus the source's bottom (m): > 0 means it has entered
    xy_distance: float  # source-to-receptacle horizontal distance (m)


def placement_check(spec: SceneSpec, object_names: list[str], object_pos: np.ndarray,
                    finger: float, target_yaw: float = 0.0) -> SuccessCheck:
    """`object_pos`: (n_objects, 3) root positions; `finger`: finger_joint angle (rad);
    `target_yaw`: the layout's rotation of the receptacle (the opening's half-extents are
    measured at the authored orientation, so the offset is rotated back into that frame)."""
    src = object_pos[find_object(object_names, spec.source)]
    tgt = object_pos[find_object(object_names, spec.target)]
    off = src[:2] - tgt[:2]
    if target_yaw:
        c, s = np.cos(target_yaw), np.sin(target_yaw)
        off = np.array([c * off[0] + s * off[1], -s * off[0] + c * off[1]])
    dx, dy = np.abs(off)
    in_fp = bool(dx < spec.target_half_xy[0] and dy < spec.target_half_xy[1])
    rim = tgt[2] + spec.target_rim
    bottom = src[2] + spec.source_bottom
    depth = float(rim - bottom)
    released = bool(finger < GRIPPER_OPEN_BELOW)
    if spec.relation == "in":
        ok = released and in_fp and depth > RIM_MARGIN
        strict = ok and bottom + spec.source_half_height < rim
    elif spec.relation == "on":  # resting on the top surface (within 2 cm of it), inside its outline
        ok = released and in_fp and -0.02 < -depth < 0.02
        strict = ok
    else:  # directional, robot frame: +y = left, +x = front (away from the robot)
        axis = {"left_of": (0, 1), "right_of": (0, -1), "front_of": (1, 0), "behind": (-1, 0)}[spec.relation]
        d = src[:2] - tgt[:2]
        n = float(np.hypot(*d))
        cos = (d[0] * axis[0] + d[1] * axis[1]) / n if n > 1e-6 else -1.0
        on_table = bottom < tgt[2] + spec.target_rim - 0.01  # not on top of the reference
        ok = released and cos > np.cos(np.radians(45)) and on_table and not in_fp
        strict = ok
    return SuccessCheck(ok, bool(strict), released, in_fp, depth, float(np.hypot(dx, dy)))


def first_held(flags: np.ndarray, hold: int = HOLD_STEPS) -> int:
    """First index from which `flags` stays True for `hold` consecutive steps; -1 if never."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= hold:
            return i - hold + 1
    return -1


MIN_SOURCE_MOVE_M = 0.05  # directional relations: the source must have been moved at least this far


def score_trajectory(spec: SceneSpec, object_names: list[str], object_pos: np.ndarray,
                     finger: np.ndarray, target_yaw: float | np.ndarray = 0.0) -> dict[str, float | int | bool]:
    """Placement outcome of a recorded episode (object_pos (T, n, 3), finger (T,)), so success
    can be recomputed from steps.npz whenever the rule changes. `target_yaw`: the receptacle's yaw
    relative to its authored orientation, one value or one per step (it can be pushed round).

    success: the placement held for HOLD_STEPS (1 s) at some point (first_success_step >= 0).
    success_final: the check passes on the last state (the policy sometimes re-grasps after
    placing, so this undercounts placements; it was the reported success before 2026-12-24)."""
    yaws = np.broadcast_to(np.asarray(target_yaw, dtype=float), (len(object_pos),))
    checks = [placement_check(spec, object_names, p, f, float(y)) for p, f, y in zip(object_pos, finger, yaws)]
    ok = np.array([c.success for c in checks])
    strict = np.array([c.success_strict for c in checks])
    if spec.relation in ("left_of", "right_of", "front_of", "behind"):
        si = find_object(object_names, spec.source)
        moved = np.linalg.norm(object_pos[:, si, :2] - object_pos[0, si, :2], axis=-1) > MIN_SOURCE_MOVE_M
        ok, strict = ok & moved, strict & moved
    last = checks[-1]
    first = first_held(ok)
    return {
        "success": bool(first >= 0), "success_strict": bool(first_held(strict) >= 0),
        "success_final": bool(ok[-1]), "first_success_step": first,
        "final_depth_m": last.depth, "final_xy_distance_m": last.xy_distance,
        "final_released": last.released, "final_in_footprint": last.in_footprint,
        "geometry_provisional": spec.scene_id in PROVISIONAL_GEOMETRY,
    }
