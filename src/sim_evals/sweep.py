"""Sweep specs: expand closed-loop conditions into cells and shard them over workers.

Isaac-free (the SLURM launcher and the aggregator import it). A sweep is a TOML file. Either a
grid, every modifier at every strength:

    name = "e1-strength"
    scenes = [1, 2, 3]
    cfg_scales = [1.0, 3.0, 5.0, 7.0]
    modifiers = ["none"]          # "none" or keys of tasks.MODIFIERS / free text
    seeds = 10                    # seeds 0..9 (or a list)
    max_steps = 450               # 30 s at 15 Hz (the env's limit)

or an explicit list of conditions (fields of Condition; omitted ones take their defaults):

    [[conditions]]
    modifier = "slower"
    clamp = true                  # E3: video held to the base instruction's plan
    [[conditions]]
    modifier = "lift_high"
    mod_w = 10.0                  # E4: modifier-only guidance weight
    mod_target = "both"

Optionally ``layouts = 8`` (layouts 1..8, or a list; 0 = the authored scene, the default):
randomised start placements of the source and receptacle (tasks.sample_layout). Every
condition runs at every (scene, layout, seed), so comparisons are paired within a layout.

Every (scene, layout, seed, condition) is one cell = one episode, recorded to
<sweep dir>/cells/<cell key>/. A cell is done when its meta.json exists (episodes are written
to a temporary directory and renamed when finished), so workers can be killed and rerun.

Sharding: the unit is a pair group, all conditions of one (scene, layout, seed). Groups are ordered
seed-major and dealt round-robin to tasks, so the conditions being compared always run in the
same process on the same GPU, and a failed task loses whole groups, never one condition. A
worker runs one Isaac process per scene in its share (Isaac Lab can't rebuild a different
scene in one process).
"""

from __future__ import annotations

import dataclasses
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sim_evals.tasks import SCENES, SceneId

NO_MODIFIER = "none"


@dataclass(frozen=True)
class Condition:
    """What varies between cells of one (scene, seed): the instruction and the server settings
    (policies.dreamzero.DZSettings)."""

    modifier: str = NO_MODIFIER  # NO_MODIFIER, a tasks.MODIFIERS key, or free text
    cfg_scale: float = 5.0
    clamp: bool = False
    mod_w: float | None = None
    mod_target: Literal["video", "both"] = "video"

    def __post_init__(self) -> None:
        if self.clamp and self.mod_w is not None:
            raise ValueError(f"{self}: clamp and mod_w can't be combined")
        if self.mod_target not in ("video", "both"):
            raise ValueError(f"{self}: mod_target must be 'video' or 'both'")

    @property
    def key(self) -> str:
        k = f"{self.modifier.replace(' ', '_')}-w{self.cfg_scale:g}"
        if self.clamp:
            k += "-clamp"
        if self.mod_w is not None:
            k += f"-e4{self.mod_target[0]}{self.mod_w:g}"  # e.g. -e4v10 (video), -e4b10 (both)
        return k

    @property
    def is_reference(self) -> bool:
        """The condition every other one is compared with: default strength, no edits."""
        return self == Condition()

    def settings(self) -> dict:
        """The DZSettings fields."""
        return {"cfg_scale": self.cfg_scale, "clamp": self.clamp, "mod_w": self.mod_w,
                "mod_target": self.mod_target}


@dataclass(frozen=True)
class Cell:
    scene: SceneId
    seed: int
    condition: Condition
    layout: int = 0  # 0 = authored placement

    @property
    def key(self) -> str:
        lay = f"-L{self.layout:02d}" if self.layout else ""
        return f"s{self.scene}{lay}-{self.condition.key}-seed{self.seed:03d}"

    def sort_key(self) -> tuple:
        return (self.scene, self.layout, self.seed, self.condition.key)


@dataclass(frozen=True)
class SweepSpec:
    name: str
    scenes: tuple[SceneId, ...]
    conditions: tuple[Condition, ...]
    seeds: tuple[int, ...] = tuple(range(10))
    modifier_from_step: int = 0
    modifier_template: str = "{base} {modifier}"
    max_steps: int = 450
    stop_after_success_steps: int = -1  # full episodes by default (behaviour after success is data too)
    video_scale: float = 0.5
    record_every: int = 1  # server records activations on every k-th chunk (~11 MB per recorded chunk)
    layouts: tuple[int, ...] = (0,)
    description: str = ""

    def __post_init__(self) -> None:
        bad = [s for s in self.scenes if s not in SCENES]
        if bad or not self.scenes or not self.conditions or not self.seeds:
            raise ValueError(f"sweep {self.name}: empty axis or unknown scene {bad}")
        keys = [c.key for c in self.conditions]
        if len(set(keys)) != len(keys):
            raise ValueError(f"sweep {self.name}: duplicate conditions {sorted(keys)}")
        if not self.layouts or len(set(self.layouts)) != len(self.layouts) or min(self.layouts) < 0:
            raise ValueError(f"sweep {self.name}: bad layouts {self.layouts}")
        if self.layouts != (0,) and not any(c.is_reference for c in self.conditions):
            raise ValueError(f"sweep {self.name}: randomised layouts need the reference condition "
                             "(no modifier, strength 5) at every layout for paired comparisons")

    @classmethod
    def load(cls, path: Path) -> SweepSpec:
        raw = tomllib.loads(path.read_text())
        seeds = raw.pop("seeds", 10)
        raw["seeds"] = tuple(range(seeds)) if isinstance(seeds, int) else tuple(seeds)
        raw["scenes"] = tuple(raw.get("scenes", ()))
        lay = raw.pop("layouts", None)
        if lay is not None:
            raw["layouts"] = tuple(range(1, lay + 1)) if isinstance(lay, int) else tuple(lay)
        conds = [Condition(**c) for c in raw.pop("conditions", [])]
        mods, scales = raw.pop("modifiers", None), raw.pop("cfg_scales", None)
        if mods is not None or scales is not None:  # grid form
            conds += [Condition(m, float(w)) for m in (mods or [NO_MODIFIER]) for w in (scales or [5.0])]
        raw["conditions"] = tuple(conds)
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        return cls(**raw)

    def cells(self) -> list[Cell]:
        return sorted((Cell(sc, sd, c, lay) for sc in self.scenes for lay in self.layouts
                       for sd in self.seeds for c in self.conditions), key=Cell.sort_key)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def shard(spec: SweepSpec, n_tasks: int, task: int) -> list[Cell]:
    """Cells of array task `task` (0-based) out of n_tasks, in (scene, seed, ...) order."""
    if not 0 <= task < n_tasks:
        raise ValueError(f"task {task} not in [0, {n_tasks})")
    groups = sorted({(c.seed, c.layout, c.scene) for c in spec.cells()})
    mine = set(groups[task::n_tasks])
    return [c for c in spec.cells() if (c.seed, c.layout, c.scene) in mine]


def cell_dir(sweep_dir: Path, cell: Cell) -> Path:
    return sweep_dir / "cells" / cell.key


def is_done(sweep_dir: Path, cell: Cell) -> bool:
    return (cell_dir(sweep_dir, cell) / "meta.json").exists()


def progress(spec: SweepSpec, sweep_dir: Path) -> dict[str, int]:
    cells = spec.cells()
    done = sum(is_done(sweep_dir, c) for c in cells)
    return {"cells": len(cells), "done": done, "todo": len(cells) - done}


def write_spec(spec: SweepSpec, sweep_dir: Path) -> None:
    """Record the spec next to the results; refuse to mix two different specs in one directory."""
    sweep_dir.mkdir(parents=True, exist_ok=True)
    path = sweep_dir / "sweep.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(spec.to_json())):
        raise ValueError(f"{path} holds a different spec; use a new sweep name or directory")
    path.write_text(json.dumps(spec.to_json(), indent=2))
