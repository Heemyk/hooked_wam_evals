"""Scenes, instructions, manner modifiers and success checks.

Instructions follow DreamZero's reference sim client wording.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneSpec:
    scene_id: int
    instruction: str
    source: str  # object to move (substring of rigid-body prim name)
    target: str  # receptacle


SCENES: dict[int, SceneSpec] = {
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


def find_object(names: list[str], key: str) -> int | None:
    key = key.lower()
    hits = [i for i, n in enumerate(names) if key in n.lower()]
    return hits[0] if hits else None


def success_heuristic(spec: SceneSpec, object_names: list[str], object_pos: np.ndarray) -> dict:
    """Final-pose heuristic (the env has no success term). Thresholds as in
    vLLM-Omni's droid_sim_eval_client; validate against videos before trusting."""
    i, j = find_object(object_names, spec.source), find_object(object_names, spec.target)
    if i is None or j is None:
        return {"success": None, "reason": f"objects not found in {object_names}"}
    src, tgt = object_pos[i], object_pos[j]
    xy = float(np.linalg.norm(src[:2] - tgt[:2]))
    dz = float(src[2] - tgt[2])
    return {"success": bool(xy < 0.12 and dz > -0.08), "xy_distance": xy, "z_delta": dz}
