"""Scenes, instructions, manner modifiers and the placement (success) check.

Instructions follow DreamZero's reference sim client wording.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

SceneId = Literal[1, 2, 3]  # the scenes DROID env's set_scene() knows; tyro shows them as choices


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
    return template.format(base=base, modifier=modifier_text(modifier))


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
                    finger: float) -> SuccessCheck:
    """`object_pos`: (n_objects, 3) root positions; `finger`: finger_joint angle (rad)."""
    src = object_pos[find_object(object_names, spec.source)]
    tgt = object_pos[find_object(object_names, spec.target)]
    dx, dy = np.abs(src[:2] - tgt[:2])
    in_fp = bool(dx < spec.target_half_xy[0] and dy < spec.target_half_xy[1])
    rim = tgt[2] + spec.target_rim
    bottom = src[2] + spec.source_bottom
    depth = float(rim - bottom)
    released = bool(finger < GRIPPER_OPEN_BELOW)
    ok = released and in_fp and depth > RIM_MARGIN
    strict = ok and bottom + spec.source_half_height < rim
    return SuccessCheck(ok, bool(strict), released, in_fp, depth, float(np.hypot(dx, dy)))


def first_held(flags: np.ndarray, hold: int = HOLD_STEPS) -> int:
    """First index from which `flags` stays True for `hold` consecutive steps; -1 if never."""
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= hold:
            return i - hold + 1
    return -1


def score_trajectory(spec: SceneSpec, object_names: list[str], object_pos: np.ndarray,
                     finger: np.ndarray) -> dict[str, float | int | bool]:
    """Placement outcome of a recorded episode (object_pos (T, n, 3), finger (T,)), so success
    can be recomputed from steps.npz whenever the rule changes."""
    checks = [placement_check(spec, object_names, p, f) for p, f in zip(object_pos, finger)]
    last = checks[-1]
    return {
        "success": last.success, "success_strict": last.success_strict,
        "first_success_step": first_held(np.array([c.success for c in checks])),
        "final_depth_m": last.depth, "final_xy_distance_m": last.xy_distance,
        "final_released": last.released, "final_in_footprint": last.in_footprint,
    }
