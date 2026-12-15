"""Scenes, instructions, manner modifiers and success checks.

Instructions follow DreamZero's reference sim client wording.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

SceneId = Literal[1, 2, 3]  # the scenes DROID env's set_scene() knows; tyro shows them as choices


@dataclass(frozen=True)
class SceneSpec:
    scene_id: SceneId
    instruction: str
    source: str  # object to move (substring of rigid-body prim name)
    target: str  # receptacle


SCENES: dict[SceneId, SceneSpec] = {
    1: SceneSpec(1, "put the cube in the bowl", "cube", "bowl"),
    2: SceneSpec(2, "pick up the can and put it in the mug", "can", "mug"),
    3: SceneSpec(3, "put the banana in the bin", "banana", "bin"),
}

# Manner modifiers from the proposal (Table: behaviours). Extend freely.
MODIFIERS: dict[str, str] = {
    "slower": "slowly",
    "faster": "quickly",
    "much_slower": "very slowly",
    "lower_elbow": "keeping the elbow low",
    "higher_elbow": "keeping the elbow high",
    "smoother": "smoothly",
    "gentler": "gently",
    "from_left": "approaching from the left",
    "from_right": "approaching from the right",
    "from_above": "approaching from above",
}


def compose_instruction(base: str, modifier: str | None, template: str = "{base} {modifier}") -> str:
    if not modifier:
        return base
    text = MODIFIERS.get(modifier, modifier)  # key or free text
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


@dataclass(frozen=True)
class SuccessCheck:
    success: bool
    xy_distance: float  # source-to-target horizontal distance (m)
    z_delta: float  # source height minus target height (m)


def success_heuristic(spec: SceneSpec, object_names: list[str], object_pos: np.ndarray) -> SuccessCheck:
    """Final-pose heuristic (the env has no success term). Thresholds as in
    vLLM-Omni's droid_sim_eval_client. Known too lenient: it accepts an object resting
    on the receptacle's rim. Validate against videos before trusting."""
    src = object_pos[find_object(object_names, spec.source)]
    tgt = object_pos[find_object(object_names, spec.target)]
    xy = float(np.linalg.norm(src[:2] - tgt[:2]))
    dz = float(src[2] - tgt[2])
    return SuccessCheck(success=xy < 0.12 and dz > -0.08, xy_distance=xy, z_delta=dz)
