"""Closed-loop rollouts in the Isaac Lab DROID scenes against a remote policy.

Examples:
  # DreamZero via the instrumented server (per-chunk seeded noise + activation logging)
  python scripts/run_rollouts.py --exp-name smoke --scene 1 --episodes 2 --host <HOST> --port <PORT>

  # Prompt dose-response cell: modifier from the start
  python scripts/run_rollouts.py --exp-name A1 --scene 1 --modifier slower --episodes 50

  # Mid-episode steer at step 150 (10 s)
  python scripts/run_rollouts.py --exp-name D3 --modifier slower --modifier-from-step 150

  # Stock server (upstream or vLLM-Omni): no dz_control field
  python scripts/run_rollouts.py --no-instrumented --path /v1/realtime/robot/openpi
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import tyro

from sim_evals.policies.base import ChunkedPolicy
from sim_evals.policies.dreamzero import DreamZeroClient, NoiseMode
from sim_evals.policies.openpi_jointpos import OpenPIJointPosClient
from sim_evals.isaac_app import isaac_app
from sim_evals.recording import git_info
from sim_evals.rollout_spec import RolloutSpec
from sim_evals.tasks import SCENES, InstructionSchedule, SceneId

REPO = Path(__file__).resolve().parents[1]
STEPS_PER_SECOND = 15  # env control rate (sim dt 1/120 s, decimation 8)


class PolicyKind(StrEnum):
    dreamzero = "dreamzero"
    openpi = "openpi"


@dataclass
class Config:
    exp_name: str = "dev"
    out_root: Path = REPO / "runs"
    # task
    scene: SceneId = 1
    instruction: str | None = None  # override the scene's instruction (None = use the scene's)
    modifier: str | None = None  # key of tasks.MODIFIERS or free text (None = no modifier)
    modifier_from_step: int = 0
    modifier_template: str = "{base} {modifier}"
    episodes: int = 10  # seeds; each seed runs once per entry of cfg_scales
    base_seed: int = 0  # seeds are base_seed, base_seed + 1, ... (sim noise + policy noise)
    stop_after_success_steps: int = -1  # negative = always run to max_steps (as sweeps do: features
    # averaged over an episode would otherwise depend on success)
    max_steps: int = 30 * STEPS_PER_SECOND  # = the env's 30 s time limit
    # policy
    policy: PolicyKind = PolicyKind.dreamzero
    host: str = "localhost"
    port: int = 8000
    path: str = ""  # "/v1/realtime/robot/openpi" for vLLM-Omni
    open_loop_horizon: int = 8
    instrumented: bool = True
    record_activations: bool = True
    noise: NoiseMode = NoiseMode.per_chunk
    fixed_noise_seed: int = 1140  # used when noise == fixed (1140 = stock DreamZero)
    # guidance strengths on the imagined video (DreamZero default 5); every seed runs each, paired
    cfg_scales: tuple[float, ...] = (5.0,)
    # sim
    headless: bool = True
    device: str = "cuda:0"
    video_scale: float = 0.5


def make_policy(cfg: Config) -> ChunkedPolicy:
    match cfg.policy:
        case PolicyKind.dreamzero:
            return DreamZeroClient.from_cfg_scales(
                cfg.host, cfg.port, cfg.path, cfg.open_loop_horizon, cfg.instrumented, cfg.record_activations,
                cfg.noise, cfg.fixed_noise_seed, cfg_scales=cfg.cfg_scales)
        case PolicyKind.openpi:
            return OpenPIJointPosClient(cfg.host, cfg.port, cfg.open_loop_horizon)


def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO)
    schedule = InstructionSchedule.build(cfg.instruction or SCENES[cfg.scene].instruction, cfg.modifier,
                                         cfg.modifier_from_step, cfg.modifier_template)

    run_dir = cfg.out_root / cfg.exp_name / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = RolloutSpec(cfg.scene, schedule, cfg.modifier, cfg.modifier_from_step, cfg.episodes,
                       cfg.base_seed, cfg.max_steps, cfg.video_scale, cfg.device, cfg.stop_after_success_steps)
    with isaac_app(cfg.headless, cfg.device):
        from sim_evals.rollout import run  # Isaac-dependent: only importable once the app is up

        policy = make_policy(cfg)  # connect after the (slow) app launch so the socket isn't idle
        meta = {"config": asdict(cfg), "git": git_info(REPO), "policy": policy.metadata,
                "schedule": schedule.segments}
        try:
            run(spec, policy, run_dir, meta)
        finally:
            policy.close()


if __name__ == "__main__":
    main(tyro.cli(Config))
