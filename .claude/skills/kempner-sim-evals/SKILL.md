---
name: kempner-sim-evals
description: Use when running, submitting, monitoring or debugging sim-evals work on the Kempner AI cluster (FASRC): connecting over SSH, syncing code, building the Apptainer images, launching sweeps or other SLURM jobs, checking GPU usage or caps, or pulling results. Project-specific facts verified on the cluster; the general handbook rules are in the cluster-storage and reproducible-research skills.
---

# sim-evals on the Kempner cluster

Verified on 2026-12-22. Re-check anything marked (verify) before relying on it.

## Connection (laptop-side; never on the cluster)

- Claude runs on the laptop and reaches the cluster only through an SSH master connection that the
  user opens in their own terminal: `ssh -fN kempner` (password + 2FA; lasts 12 h). `!`-prefixed
  commands can't answer the 2FA prompt. Never ask for, store or type the user's password.
- `infra/kempner/kctl.sh check` tells whether the master is up. If not, ask the user to reopen it.
- Every cluster command goes through `infra/kempner/kctl.sh` (sync, submit, status, log, cancel, pull)
  or `ssh kempner '...'`. Keep remote commands light: login nodes are for submitting and file
  management only. Never run Python workloads, builds or downloads on the login node: submit a job.

## Account, partitions, caps

- Account: `kempner_ba_lab` (fairshare ~0.98 on 2026-12-22). Also in `ba_lab` (FASRC side, fairshare ~0.01: don't use).
- Caps (handbook 1.6): at most 16 GPUs held at once per user, 96 per lab account, across `kempner`,
  `kempner_h100`, `kempner_h200` and `kempner_rtx`. 2-day limit per job. `kempner_requeue` is
  outside the caps but preemptible: only for resumable work (sweeps are resumable).
- `kempner_rtx` = RTX PRO 6000 Blackwell 96 GB, 8/node, max 16 cores and 180 GB RAM per GPU. The only
  GPUs with RT cores, so Isaac Sim (rendering) runs only there.
- `kempner_h100` = H100 80 GB (the frozen Modal serving config was 2x H100).
- `kempner_cpu` = CPU-only: 32 cores / 128 GB per user, `-t` required. Builds and downloads go there
  (they don't count toward GPU caps).
- Before a large submission, check what the user and lab hold (dashboard or `kctl.sh status`), and
  never exceed 16 GPUs in flight. Ask the user before submitting anything over ~8 GPUs or ~1 day.

## Layout (infra/kempner/env.sh is the source of truth)

| Path | What |
|---|---|
| `/n/holylabs/LABS/kempner_ba_lab/Lab/akalam/sim-evals` | code (rsync'd by `kctl.sh sync`; no .git, commit in `.sync_info.json`) |
| `.../Lab/akalam/images/{sim,dreamzero}.sif` | Apptainer images |
| `.../Lab/akalam/envs/sim-evals` | the sim's uv env (only runs inside `sim.sif`) |
| `.../Lab/akalam/checkpoints` | DreamZero-DROID + Wan2.1 parts (`hf/` is the HF cache the server reads) |
| `.../Lab/akalam/assets` | DROID scene assets (`$REPO/assets` links here) |
| `/n/netscratch/kempner_ba_lab/Lab/akalam/runs/<sweep>` | sweep outputs (purged after 60 days: copy keepers to lab storage or `results/`) |
| `/n/netscratch/.../akalam/dz_logs/<sweep>` | server-side per-chunk records (activations) |
| `/n/netscratch/.../akalam/logs` | SLURM stdout (`%x-%j.out`, arrays `%x-%A_%a.out`) |

There is no `Users/akalam` folder on holylabs; `Lab/akalam` is used instead.

## Why containers

Compute nodes run Rocky 8.10 (glibc 2.28). Isaac Sim wheels need glibc >= 2.35, so the sim runs
inside `sim.sif` (Ubuntu 22.04 OS layer; the uv env lives on lab storage). The server runs inside
`dreamzero.sif` (same recipe as the Modal image). Build with `kctl.sh submit build_images`
(fakeroot works; builds go on node-local /scratch with `SINGULARITY_BIND=` cleared).

Sim stack: Isaac Sim 6.3 / isaaclab 3.1 / Python 3.12 / torch 2.11+cu128. Isaac Sim 5.x segfaults
in `librtx.scenedb.plugin` on the RTX nodes' driver (610.x; 5.x breaks on drivers >= 590), so do
not downgrade. isaaclab 3.x quaternions are xyzw; `sim_state.py` still records wxyz.

Container fixes in `env.sh` (all required):
- `APPTAINERENV_{REQUESTS_CA_BUNDLE,SSL_CERT_FILE,CURL_CA_BUNDLE}`: the host exports Rocky's CA
  path, which does not exist in Debian/Ubuntu images (downloads fail with a TLS error otherwise).
- `VK_ICD_FILENAMES` -> `infra/kempner/nvidia_icd.json`: the host ICD names an absolute
  `/usr/lib64` path absent in the container (`ERROR_INCOMPATIBLE_DRIVER` otherwise).
- `/usr/share/nvidia` bound (nvoptix.bin for the RTX renderer).

## Jobs (infra/kempner/jobs/)

| Job | Partition | Purpose |
|---|---|---|
| `build_images` | kempner_cpu | build `sim.sif` / `dreamzero.sif` (`IMAGES_TO_BUILD=sim` for one) |
| `setup_sim_env` | kempner_cpu | `uv sync --locked` inside sim.sif + scene assets |
| `download_ckpt` | kempner_cpu | DreamZero-DROID + Wan2.1 files into `$CKPT` |
| `probe_rtx` | kempner_rtx, 1 GPU, 20 min | driver, Vulkan, Isaac smoke test |
| `sweep` | kempner_rtx, 2 GPUs/task | one sweep worker per array task (server + Isaac on one node) |

Submit with `kctl.sh submit <job> [K=V ...] [-- <sbatch args>]`. Chain with
`-- --dependency=afterok:<id>`. A sweep: `kctl.sh sync`, then
`kctl.sh submit sweep SPEC=sweeps/<name>.toml -- --array=0-7` (8 tasks = 16 GPUs = the user cap;
use `%4` etc. to leave headroom). Rerunning the same array resumes.

## Monitoring

- Dashboard: `python3 infra/kempner/dashboard.py`, then http://127.0.0.1:8765 (queue, caps, GPU-hours,
  fairshare, sweep progress, logs). It queries the scheduler once a minute.
- One-off: `kctl.sh status`, `kctl.sh log <jobid>`. Don't poll faster than once a minute, and never
  `tail -f` or loop `ls` on shared storage. `sacct` here rejects windows wider than ~3 days;
  `sreport ... AccountUtilizationByUser Accounts=kempner_ba_lab -T gres/gpu -t hours` gives GPU-hours.
- KempnerInsight (web, Report tab) shows lab GPU-hours; jobstats/seff show a job's efficiency.

## Rules that bite

- Don't hold GPUs idle (interactive sessions included); cancel what you don't need.
- Ask before deleting files, rebuilding environments, downloading models, or large submissions.
- Never reset netscratch file times to dodge the purge.
- Cloud agents may only handle Level 1 data on the cluster (handbook ch. 30): ask the user if unsure.
- Sweeps: submit the full array first (`--array=0-(N-1)`); it fixes the shard count in
  `<sweep>/n_tasks`. Subset reruns (`--array=3`) then shard identically.
- `BAD GPU on <node>` (exit 75) means uncorrectable ECC on that node: resubmit the task with
  `--exclude=<node>`. Known bad: holygpu7c2313 (2026-12-23); every RTX job already excludes it.
- RTX serving reference hash is `6792cf052dff` (STARTUP CHECK MATCH expected; sweep.sbatch writes the
  verdict to `<sweep>/workers/startup-task*.txt` and stops the task on a MISMATCH); a MISMATCH means
  don't pool that task's data.
