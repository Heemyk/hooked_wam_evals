"""GIFs from recorded episodes (needs ffmpeg on PATH).

  python scripts/make_gifs.py runs/e1-closed --fps 10 --height 180

Writes, per episode, <episode>/episode.gif (ext1 | ext2 | wrist side by side), and, per run with
policy variants (e.g. --cfg-scales 5 1), <run>/compare_seed<k>.gif: the paired episodes of one
seed stacked top to bottom (exterior camera 1), in variant order. Shorter episodes (stopped after
success) hold their last frame. The caption is printed and written to <run>/gifs.md.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import tyro

RECORD_FPS = 15  # EpisodeRecorder.finalize default
PALETTE = "split[x][y];[x]palettegen=max_colors=128[p];[y][p]paletteuse=dither=bayer"


def _ffmpeg(inputs: list[Path], graph: str, out: Path) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for i in inputs:
        cmd += ["-i", str(i)]
    subprocess.run(cmd + ["-filter_complex", graph, str(out)], check=True)


def episode_gif(ep: Path, fps: int, height: int) -> Path:
    out = ep / "episode.gif"
    s = f"scale=-2:{height}"
    _ffmpeg([ep / f"cam_{k}.mp4" for k in ("ext1", "ext2", "wrist")],
            f"[0:v]{s}[a];[1:v]{s}[b];[2:v]{s}[c];[a][b][c]hstack=3,fps={fps},{PALETTE}", out)
    return out


def compare_gif(eps: list[Path], n_steps: list[int], out: Path, fps: int, height: int) -> Path:
    longest = max(n_steps)
    parts = [f"[{i}:v]scale=-2:{height},tpad=stop_mode=clone:stop_duration={(longest - n) / RECORD_FPS:.3f}[v{i}]"
             for i, n in enumerate(n_steps)]
    stack = "".join(f"[v{i}]" for i in range(len(eps)))
    _ffmpeg([e / "cam_ext1.mp4" for e in eps], ";".join(parts) + f";{stack}vstack={len(eps)},fps={fps},{PALETTE}",
            out)
    return out


def describe(meta: dict) -> str:
    v = ", ".join(f"{k}={x}" for k, x in meta.get("variant", {}).items()) or "default"
    s = meta["success"]
    return (f"seed {meta['seed']}, {v}: success={s['success']} (first at step {meta.get('first_success_step', -1)}), "
            f"{meta['n_steps']} steps")


def main(roots: tyro.conf.Positional[list[Path]], fps: int = 10, height: int = 180) -> None:
    for root in roots:
        runs: dict[Path, list[tuple[dict, Path]]] = defaultdict(list)
        for meta_path in sorted(root.rglob("episodes/ep_*/meta.json")):
            runs[meta_path.parent.parent.parent].append((json.loads(meta_path.read_text()), meta_path.parent))
        for run_dir, eps in runs.items():
            lines = [f"# GIFs for {run_dir.name}", ""]
            for meta, ep in eps:
                out = episode_gif(ep, fps, height)
                lines.append(f"- `{out.relative_to(run_dir)}`: {describe(meta)}")
            by_seed: dict[int, list[tuple[dict, Path]]] = defaultdict(list)
            for meta, ep in eps:
                by_seed[meta["seed"]].append((meta, ep))
            for seed, group in sorted(by_seed.items()):
                if len(group) < 2:
                    continue
                out = compare_gif([e for _, e in group], [m["n_steps"] for m, _ in group],
                                  run_dir / f"compare_seed{seed}.gif", fps, height)
                order = "; top to bottom: " + " | ".join(describe(m) for m, _ in group)
                lines.append(f"- `{out.relative_to(run_dir)}`{order}")
            (run_dir / "gifs.md").write_text("\n".join(lines) + "\n")
            print("\n".join(lines))


if __name__ == "__main__":
    tyro.cli(main)
