"""Rollout parameters (Isaac-free, so entry scripts can build it before the app launches)."""

from __future__ import annotations

from dataclasses import dataclass

from sim_evals.tasks import InstructionSchedule, SceneId


@dataclass(frozen=True)
class RolloutSpec:
    scene: SceneId
    schedule: InstructionSchedule
    modifier: str | None
    modifier_from_step: int
    episodes: int
    base_seed: int
    max_steps: int
    video_scale: float
    device: str
