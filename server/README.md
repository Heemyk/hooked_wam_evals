# DreamZero policy server (GPU box)

Three ways to serve DreamZero-DROID. All three speak the same RoboArena websocket
protocol, so `scripts/run_rollouts.py` talks to any of them.

| Server | GPUs | Noise control | Activations | Use for |
|---|---|---|---|---|
| `server/dreamzero_instrumented.py` (this dir, wraps upstream) | 1×80 GB (or 2 for CFG-parallel) | per-chunk video/action seeds, noise logged | yes: hooks on all DiT blocks | **all research runs** |
| upstream `socket_test_optimized_AR.py` | ≥2 (CFG-parallel) | none (seed 1140 every chunk) | no | reference numbers |
| vLLM-Omni `vllm serve ... --omni` | 1 (`dreamzero.yaml`) or 2 (`dreamzero_tp1_cfg2.yaml`) | none (fixed `seed` in model_config) | no (patchable, but it runs in mp workers with paged KV + step cache) | fast behaviour-only sweeps, *after* checking it matches upstream |

**Both stock servers draw the same noise on every chunk and every episode**, and
draw video and action noise from the same seed. So repeated episodes differ only
through the sim's gripper-observation noise and kernel nondeterminism. That is
fine for a success rate, but not for any distributional measurement (RQ1 dose
response, RQ2 noise decomposition). The instrumented server fixes this.

## Bring-up

```bash
# Ubuntu 22.04, CUDA 12.9+, Python 3.11
git clone https://github.com/dreamzero0/dreamzero && cd dreamzero
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu129
MAX_JOBS=8 pip install --no-build-isolation flash-attn
hf download GEAR-Dreams/DreamZero-DROID --repo-type model --local-dir ./checkpoints/DreamZero-DROID

# 1) self-test: same seeds give the same actions, different seeds give different ones; hooks fire
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
  /path/to/sim-evals/server/dreamzero_instrumented.py \
  --model-path ./checkpoints/DreamZero-DROID --log-root /data/dz_logs --self-test
python -c "import numpy as np,glob; f=np.load(sorted(glob.glob('/data/dz_logs/selftest-0/*.npz'))[0]); print({k:f[k].shape for k in f})"

# 2) serve (binds 127.0.0.1 by default, no auth: reach it over an SSH tunnel, never an open port;
#    --host 0.0.0.0 only behind a tunnel, as modal_app.py does)
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
  /path/to/sim-evals/server/dreamzero_instrumented.py \
  --model-path ./checkpoints/DreamZero-DROID --port 8000 --log-root /data/dz_logs
```

Flags worth knowing:
- `--no-enable-dit-cache`: run all 16 denoising steps (DiT caching skips ~3/4 of
  them, and skipped steps have no activations). This costs ~3–4× latency, so use it
  for probing datasets only.
- `--record-branches both`: also record the unconditional CFG branch (only with nproc=1).
- `--full-action-tokens`: store the (24, D) action-token activations as well as the pooled means.
- `--record-block-stride 4`: store every 4th block to cut storage.

## What a chunk record contains

`<log_root>/<session_id>/chunk_XXXX.npz` (join to the client's `chunks.jsonl` on
`session_id` + `chunk_index`):

- `noise_video` (1,16,2,h,w) and `noise_action` (1,24,action_dim): the exact ε_o and ε_a
- `video_seed`, `action_seed`
- `timesteps`: timestep of each denoising call that actually ran
- `act_index` (N,3): rows of (branch, step, block)
- `act_video_mean`, `act_action_mean`, `act_state_mean` (N,1,D): pooled residual
  stream after each block
- `act_action_tokens` (N,1,24,D) if enabled
- `video_pred_latents`: the imagined chunk; decode offline with the Wan VAE
- `action_chunk` (24,8): what was returned
- `split_video_action`, `seq_lens`: the token layout. **Check these on first
  run.** If `seq_lens` ≠ n_video + 24 + n_state, the split assumption is wrong and
  only `act_all_mean` is stored.

Rough storage (D=5120, 40 blocks, fp16, cond branch, pooled): ~1.2 MB per step that
ran. With DiT caching (~4–5 steps) that is ~6 MB/chunk, about 0.35 GB per 30 s
episode (57 chunks). Without caching it is ~4× that.

## Verified on Modal A100-80GB (2026-12-15, `server/modal_app.py`)

- **Memory.** Fits on one 80 GB GPU (peak about 60 GB) with CFG branches run one after
  the other. Loading needs about 180 GiB of host RAM at peak, because upstream builds
  the model in fp32 and loads the base Wan2.1 DiT before DreamZero's weights.
- **Latency.** The first query after boot takes about 146 s (one-off warm-up). The first
  query of a new session takes about 34 s. A warm query takes **about 6 s** with DiT
  caching (8 of 16 steps computed).
- **Seeds.** With the same video and action seeds, actions are bit-identical
  (max|Δa| = 0). Different seeds give max|Δa| = 0.46.
- **Token layout.** Denoising calls have 1785 tokens: 1760 video tokens (2 latent frames
  × 22×40 patches) + 24 action + 1 state. The `[video | action | state]` split holds.
- **The first call of a chunk is not a denoising step.** It has 880 tokens (1 frame):
  a KV-cache prefill of the clean observation frame at timestep 0. Its `layout` row
  has `split_ok=0`, and only `act_all_mean` is stored for it. Drop step 0 in analysis.
- **Noise size.** ε_o is (1,16,2,44,80) = 112,640 dimensions, because the three cameras
  are tiled into one 352×640 frame. That is 4× the proposal's estimate. ε_a is (1,24,32)
  (action dimension padded to 32; 8 are used).
- **Timesteps computed** with the cache on: 999, 986, 972, 892, 749, 535, 416, 249.

## Frozen serving config (2026-12-15)

All research data uses: **2x H100 80GB, CFG-parallel (rank 0 = conditional pass), attention
backend `torch` (PyTorch SDPA), DiT cache on, torch 2.8.0+cu129** (`SERVE_*` constants in
`modal_app.py`). Kernels set the numerics, so don't mix data across configs; every reply's
`debug["serving"]` records the config so a dataset can be checked.

Benchmark, one 30 s episode (scene 1, 450 steps, 57 queries; the cube landed in the bowl):

| | A100, 1 GPU (before) | 2x H100 |
|---|---|---|
| Server model time per query (median) | 7.0 s | 1.67 s |
| Client round trip per query (median) | 8.1 s | 1.71 s |
| Wire + (de)serialisation per query | (not measured) | 0.01 s |
| Episode wall time | ~9.5 min (est.) | 5.3 min |

Where the 5.3 min went: policy 177 s (82 s of it the first two warm-up queries, since fixed by a
3-query startup warm-up), sim stepping 111 s (0.22 s/step rendering three 720p cameras),
recording 20 s. Steady state is ~3.7 min per episode, now about half policy and half sim.
Cost ~$10/h (GPUs + 192 GiB memory), so ~$0.60 per episode.

Loading: the two ranks load one after another (~137 GiB peak host RAM each), so the container
needs 192 GiB, not ~280.

## Per-query research controls (`dz_control`, 2026-12-22)

Clients may add a `dz_control` dict to any request. A field that is left out keeps upstream behaviour.
The fields travel to every rank as `ChunkControl`.

| Field | Effect |
|---|---|
| `video_seed`, `action_seed` | Noise seeds for this chunk (default: upstream's 1140). |
| `cfg_scale` | Guidance strength on the video, including 1 on 2 GPUs. Both passes still run, so the negative action prediction is always logged. |
| `clamp: record\|replay\|noise`, `clamp_tag` | `record` stores this query's noisy video latents for each denoising step. `replay` feeds the latents stored under the same tag instead, so only the action stream responds to the new inputs (E2/E3). `noise` (no tag) stores the first denoising pass's video input and timestep and feeds them at every later pass, so the video never denoises (the X18 noise control). |
| `snapshot`, `restore` (tags) | Save the session state after this query, or continue from a saved one under a new session id (branching conditions from one history). Used by the closed-loop clamp arm (X4c checked it). At most 3 snapshots are kept, in host RAM. A restored state continues only under the prompt it was built with: upstream drops the history when the prompt changes, and the reply then says `debug.history_reset: true`. E4 can't follow a restore. |
| `mod_w`, `mod_prompt`, `mod_target: video\|both` | E4: a third pass on `mod_prompt` (the instruction with the modifier) adds w·(v_{l+mod} − v_l) to the guided video velocity; `both` also adds it to the action velocity. Must be on from a session's first chunk. |
| `sampler: production\|euler\|euler_inverse`, `n_steps` | E6: Euler on the same sigma schedule with the model run at every step (`n_steps`, default 16), or Euler from the final latents back to noise. |
| `store`, `inject` (tags) | E6: keep this query's final latents under a tag, or start from the latents stored under one instead of noise. |

Each record adds `cfg_scale`, `clamp_mode`, `clamp_misses`, `history_reset`, `mod_w`, `mod_actions`, `sampler`, `n_steps`, and `action_pred_cond` / `action_pred_neg`: the action velocity from each pass, per DiT step, with shape (steps, 24, 32). Only the first 8 of the 32 action dims are used. `action_pred_cond` is the velocity before E4, so under `mod_target = "both"` it is not the one executed. E4 queries also store `action_pred_mod` and `e4_mod_text_ratio` = |v_{l+mod} − v_l| / |v_l − v_neg| per step; the push applied relative to the guidance term is (w/s) times that, reported as `debug.e4_push_ratio`. E6 queries store `final_video` (1, 16, 2, 44, 80) and `final_action`.
`debug.action_cond_neg_gap` summarises the gap between the two velocities.

Budget option: `modal run --detach server/modal_app.py::serve_1gpu` uses 1× H100. It runs about 3.3 s per query, costs about half as much per hour, and shuts down after 5 min idle. Its startup check matched the 2-GPU hash.

## Closed loop verified (2026-12-15)

Modal A100 server (`modal run --detach server/modal_app.py::serve`, raw TCP tunnel) +
Isaac Sim on AWS g5.2xlarge: a 300-step scene-1 episode ran end to end (38 queries,
median 8.1 s round trip of which 7.0 s server). DreamZero grasped the cube and carried
it to the bowl rim. All 38 server records landed on the volume. Notes:
- Use `--detach`: a non-detached `modal run` is cancelled when the local CLI's
  connection drops (this killed a second episode mid-run).
- Skipping the base-DiT load is safe: all 1317 DiT parameters are in the DreamZero
  checkpoint. It cuts load to a few minutes.
- **Not bit-reproducible across server boots.** Same seeds are bit-identical within a
  boot, but a different boot gave a different action chunk (sum 7.274 vs 7.094). Pair
  comparisons within a boot, or treat boot as a random effect.
- GPU memory sits at ~78 GB of 80 after an episode (PyTorch caching allocator).
  Watch for OOM with `--full-action-tokens` or with DiT caching off.

## Still open

1. **Success heuristic is too lenient.** It accepted a cube resting at the bowl rim
   (xy 0.11 m). Tighten it (e.g. require the cube inside the bowl's radius and above
   its floor) and validate against videos.
2. **Frame cadence.** The reference client sends one frame per query, every 8 env
   steps (1.875 Hz), and the server stacks the last 4. Check this against
   DreamZero's training frame rate before changing `open_loop_horizon`.
3. **Cross-attention maps (C4).** Not hooked yet: flash/TE attention never
   materialises attention weights. You would recompute softmax(QKᵀ) for chosen
   heads and blocks from hooked q/k.
