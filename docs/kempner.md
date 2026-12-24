# Running sim-evals on the Kempner cluster

How the closed-loop pipeline runs on Kempner, from the laptop. The agent-facing version is
`.claude/skills/kempner-sim-evals/SKILL.md`.

## One-time setup (done 2026-12-22)

1. SSH master connection, opened in your own terminal (password + 2FA, lasts 12 h):
   `ssh -fN kempner`. `~/.ssh/config` has the `kempner` host with ControlMaster.
2. `infra/kempner/kctl.sh sync` rsyncs the repo to lab storage (no git on the cluster; the commit
   and dirty flag go in `.sync_info.json`, which every worker records).
3. CPU jobs (no GPU allocation used):
   - `kctl.sh submit build_images`: `sim.sif` (Ubuntu 22.04: Isaac Sim needs glibc 2.35, the
     nodes have 2.28) and `dreamzero.sif` (same recipe as the old Modal image).
   - `kctl.sh submit setup_sim_env`: `uv sync --locked` inside `sim.sif` (Python 3.12, isaaclab 3.1 /
     Isaac Sim 6.3: 5.x crashes on the nodes' driver 610) + DROID scene assets.
   - `kctl.sh submit download_ckpt`: DreamZero-DROID (43 GB) + Wan2.1/umt5 parts (77 GB).
4. `kctl.sh submit probe_rtx`: driver, Vulkan in the container, 30-step Isaac smoke test.

## The sweep pipeline

```
sweeps/<name>.toml ──► SweepSpec.cells()  (scene × seed × modifier × strength; one episode each)
                         │ shard(): (seed, layout, scene) groups dealt round-robin to N array tasks
                         ▼
sbatch --array=0-(N-1) sweep.sbatch       (kempner_rtx, 2 GPUs per task)
  ├─ DreamZero server  (dreamzero.sif, torchrun ×2: CFG cond on GPU 0, neg on GPU 1)
  └─ sweep_worker.py   (sim.sif, GPU 0)
       └─ one Isaac process per scene in its share
            └─ run_episode() per cell ──► runs/<name>/cells/<key>/{meta.json, steps.npz, video}
                                          server activations ──► dz_logs/<name>/
aggregate_sweep.py runs/<name> ──► features.csv, summary.md (success + Wilson CI, paired effects)
```

- **Cells, not runs.** Every episode is a cell with a stable key such as `s2-slower-w5-seed007`.
  A cell is done when its `meta.json` exists. A cell is written to `<key>.partial-<job>` and
  renamed when it finishes, so a killed job never leaves a half-cell that looks done. Rerunning the
  same array resumes. The sweep dir refuses a different spec under the same name.
- **Paired design.** All conditions of one (seed, layout, scene) share the sim seed and policy
  noise, run in the same task, on the same GPU. The aggregator reports each condition's effect as a
  paired difference from its baseline: the same settings without the modifier (e.g. `lift_high-w7`
  against `none-w7`).
- **Why one Isaac process per scene.** Isaac Lab can't reliably rebuild a different scene in one
  process, so the worker re-launches itself with `--scene k`.
- **Parallelism.** 8 tasks × 2 GPUs = 16 GPUs, the per-user cap. Each task holds its own server,
  so tasks never contend. Use `--array=0-7%4` to leave headroom for other work.
- **Pre-emption and time limits.** Tasks get SIGTERM 3 minutes before the limit. Only the
  in-flight cell is lost, so resubmitting finishes the rest (this also makes `kempner_requeue`
  usable).
- **Shard count is fixed per sweep.** The first submission must be the full array
  (`--array=0-(N-1)`); it records N in `<sweep>/n_tasks`. Rerun any subset later
  (`--array=3`) and it shards the same way.
- **Bad GPUs.** Each task checks for uncorrectable ECC errors before starting and exits 75 with
  `BAD GPU on <node>`. Resubmit that task with `--exclude=<node>` (and tell FASRC). The GPU jobs already exclude
  holygpu7c2313 (uncorrectable ECC since 2026-12-23).

Commands:

```bash
infra/kempner/kctl.sh sync
infra/kempner/kctl.sh submit sweep SPEC=sweeps/smoke.toml -- --array=0-0          # pipeline check
infra/kempner/kctl.sh submit sweep SPEC=sweeps/x9r_e5_prompts.toml -- --array=0-7
infra/kempner/kctl.sh status                       # or the dashboard
infra/kempner/kctl.sh pull /n/netscratch/kempner_ba_lab/Lab/akalam/runs/x9r-e5-prompts runs/   # then aggregate
```

## Observability

`python3 infra/kempner/dashboard.py`, then http://127.0.0.1:8765. It shows:

- GPUs held vs your 16-GPU cap and the lab's 96;
- GPU-hours (yours and per lab member, over 24 h, 7 d and 30 d, from `sreport`);
- fairshare;
- the queue with expected start times;
- 3-day job history with click-through logs;
- sweep progress.

It is read-only and makes one SSH query a minute.

## Storage

| What | Where | Lifetime |
|---|---|---|
| code, images, env, checkpoints, assets | `/n/holylabs/LABS/kempner_ba_lab/Lab/akalam` | persistent (lab quota) |
| sweep outputs, server logs, SLURM logs, caches | `/n/netscratch/kempner_ba_lab/Lab/akalam` | **purged after 60 days** |
| archived run outputs (`$RESULTS/runs/<sweep>/`) | `/n/holylabs/LABS/kempner_ba_lab/Lab/akalam/results` | persistent (lab quota) |

**Archive (since 2026-12-24).** `jobs/archive.sbatch` copies `$RUNS/<sweep>/` (every finished
episode: three videos, `steps.npz`, `chunks.npz`, `chunks.jsonl`, meta/features, plus the sweep's
summary and any probe datasets written under `$RUNS`) to `$RESULTS/runs/<sweep>/` with an
incremental rsync that never deletes, so the archive outlives the netscratch purge.
`kctl.sh submit sweep ...` queues one automatically for that sweep (`afterany`, so it runs even
if the sweep fails or is cancelled); run `kctl.sh submit archive [NAMES=a:b]` any time to top up.
About 27 MB per episode (22 MB of it the policy-input images in `chunks.npz`): the 2026-12-24
backfill was 12.5 GB / 4,750 files for all sweeps so far; X9r adds ~25 GB. Lab quota is 4 TB for
the whole lab, so this is fine; tell the user before anything would push past ~200 GB.

**Not archived: `$DZ_LOGS`** (server-side per-chunk records: pooled activations, noise, imagined
latents; ~11 MB per recorded chunk, hundreds of GB). These expire 60 days after they were written
(E1/X8 records: late February 2027). Keep what analyses need by archiving derived datasets
(e.g. `scripts/probe_blocks.py` output, which lives under `$RUNS` and so is archived), or ask the
user before copying raw records to lab storage.

The laptop copy (`runs/kempner/`, synced by the dashboard) holds only small files and exterior
videos; lab storage is the durable copy.
