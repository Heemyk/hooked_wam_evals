# Compute layout and cost

```
 ┌───────────── sim box (cheap RTX GPU) ─────────────┐        ┌──────── policy box (80 GB GPU) ────────┐
 │ Isaac Sim / Isaac Lab DROID scenes                 │  ws    │ server/dreamzero_instrumented.py       │
 │ scripts/run_rollouts.py  ──── SSH tunnel :8000 ────┼───────▶│  → actions + debug                     │
 │ runs/<exp>/... (sim state, cams, policy inputs)    │        │ /data/dz_logs/<session>/chunk_*.npz    │
 └──────────────────────┬─────────────────────────────┘        └──────────────────┬─────────────────────┘
                        └──────────── aws s3 sync ──────▶ s3://<bucket>/ ◀────────┘
                                                              │
                                                      laptop: compute_features.py, probes
```

The two boxes do not need to be in the same place. Each request is about 0.5 MB
(3×180×320 RGB), sent about every 0.5 s of sim time, so cross-region or
cross-cloud links are fine.

## Constraints

- **Isaac Sim needs RT cores.** A100 and H100 cannot run it. Use L4, A10G, L40S
  or RTX-class GPUs.
- **DreamZero-14B needs about 45–50 GB** for weights (DiT 14B + umT5-XXL +
  CLIP + VAE) in bf16, plus activations and KV cache. A single 80 GB card (H100 or
  A100-80G) runs it with CFG branches done one after the other. Two cards
  give CFG-parallel, about 2× faster. A 48 GB L40S is probably too tight unless
  you offload the text encoder (untested).

## AWS choices (us-east-1, check current prices; figures from late 2026)

| Role | Instance | GPU | ~$/h on-demand | Notes |
|---|---|---|---|---|
| Sim | `g6.2xlarge` | L4 24 GB, 8 vCPU, 32 GB RAM | ~1.0 (spot ~0.4–0.5) | cheapest workable; 1 env with 3 cameras |
| Sim | `g6e.xlarge` | L40S 48 GB | ~1.86 | NVIDIA's recommended Isaac Sim class; use only if L4 struggles |
| Policy | `p5.4xlarge` | 1× H100 80 GB | ~4–7; capacity blocks ~4.3 | not in every region; capacity blocks are a reservation, billed even when idle |
| Policy | `g6e.xlarge` | L40S 48 GB | ~1.86 | probably OOM; try only with text-encoder offload |

The sim box is cheap. The policy box is what costs money, and on AWS there is no
single-A100 instance. Before paying for AWS H100 hours, look at:
- **Harvard Kempner cluster** (proposal §Compute): H100/H200 for the policy and
  RTX PRO 6000 Blackwell (96 GB, *has* RT cores) for the sim, or for both on one
  card. Free with an allocation. Isaac Sim runs headless in an Apptainer container.
- **The hosted DreamZero API** (form in the DreamZero README). It gives
  behaviour-only baselines at no GPU cost, but no seeds or hooks.
- **On-demand single-H100 providers** are often cheaper per hour than AWS.

## Episode cost

A 30 s episode is 450 steps at 15 Hz. With `open_loop_horizon=8` that is **57
policy queries**. On 1×H100 with sequential CFG and DiT caching, expect about
5–6 s per query (upstream reports ~3 s with 2×H100 CFG-parallel). That is about
**5 min of H100 per episode**, so 1,000 episodes take ~85–100 H100-hours. Probing
runs without DiT caching cost ~3–4× more. Ways to cut cost:
- shorter episodes (`--max-steps`): most scenes finish or fail well before 30 s;
- open-loop "imagined" queries from recorded states (`chunks.npz` stores the exact
  policy inputs), with no sim in the loop;
- start with a few scenes × many seeds rather than many scenes.

## Cost hygiene (do all of these)

1. **AWS Budgets alert** at, say, $50 and $200: Billing → Budgets → email alert.
2. **Spot for the sim box.** It is stateless apart from `runs/`, so sync often.
3. **Auto-stop when idle.** Add a CloudWatch alarm on average CPU < 5% for 60 min
   with the "stop instance" action. Set it at launch, on both boxes.
4. **Keep the checkpoint on a reusable EBS volume or S3.** Do not re-download
   ~70 GB per boot, and delete volumes you no longer need, because they bill while
   stopped.
5. **Never open the policy port to the internet.** Use
   `ssh -N -L 8000:localhost:8000 policy-box` from the sim box.
6. **Avoid capacity blocks and reserved instances** unless a big sweep is
   scheduled. You pay for the whole block.

## Sim box setup (scripted)

```bash
infra/sim_box.sh launch      # key pair, SSH-from-your-IP security group, instance, 60-min idle-stop alarm
infra/sim_box.sh provision   # rsync repo, apt libs, uv sync, EULA, sim-only smoke test (~10 min first time)
infra/sim_box.sh start|stop|status|ssh|sync|pull|terminate
```

Defaults (override with env vars): g5.2xlarge, `ami-0030960bb8cb54617`, 150 GB gp3, us-east-1.
The current box is `i-0a78c94ab9dd420e5` (recorded in the gitignored `infra/.sim_box`); it's kept
stopped between sessions (~$0.40/day for the disk).

Why these choices (tested 2026-12-15):
- **Driver.** Isaac Sim 5.0 (via isaaclab 2.2) segfaults in the RTX renderer on the Dec 2026
  DLAMIs (driver 620 / CUDA 13.5). The 2025-09-02 Ubuntu 22.04 Base DLAMI has driver 570.172 and
  works. `provision_sim_box.sh` warns on an untested driver.
- **Instance.** g6.2xlarge was out of capacity in every us-east-1 AZ; g5.2xlarge (A10G, ~$1.21/h) works.
- **Speed.** First launch compiles shaders (~5 min); then ~3.9 env steps/s with three 720p cameras.

A closed-loop run, with the policy on Modal:

```bash
modal run --detach server/modal_app.py::serve   # prints POLICY_TUNNEL host:port
infra/sim_box.sh start && infra/sim_box.sh sync
infra/sim_box.sh ssh 'cd sim-evals && OMNI_KIT_ACCEPT_EULA=YES nohup .venv/bin/python scripts/run_rollouts.py \
  --exp-name smoke --episodes 1 --max-steps 300 --host <host> --port <port> > rollout.log 2>&1 &'
infra/sim_box.sh pull && infra/sim_box.sh stop
modal app list && modal app stop -y <app id>      # don't wait for the 20-min idle shutdown
```
