# sim-evals: closed-loop WAM rollouts with logged noise, activations and behaviour

Research harness for probing and steering world-action models (DreamZero-DROID
first; π0.5-DROID as the VLA control). DROID policies run zero-shot in Isaac Lab
DROID scenes, with no sim fine-tuning. Each rollout logs four things:

- **behaviour:** privileged sim state at 15 Hz (joints, all robot body poses,
  object poses) → features Φ(τ): EE speed, jerk, elbow height, clearance, approach
  direction, success;
- **observations:** raw camera feeds plus the exact images sent to the policy;
- **noise:** per-chunk video and action noise seeds and the noise tensors, set by
  the client and so reproducible;
- **activations:** per DiT block × denoising step × CFG branch × token type
  (video / action / state), plus the imagined video latents.

```
src/sim_evals/
  environments/   Isaac Lab DROID scenes (3 scenes, 2 external + wrist camera)
  policies/       ChunkedPolicy base, RoboArena ws protocol, DreamZero + openpi clients
  tasks.py        scenes, instructions, manner modifiers, mid-episode instruction schedule
  sim_state.py    privileged state capture
  recording.py    on-disk episode format (see docstring)
  features.py     behaviour features (numpy only)
scripts/
  run_rollouts.py      closed-loop rollouts (sim box)
  compute_features.py  runs → features.csv (anywhere)
server/
  dreamzero_instrumented.py  DreamZero server with noise control + activation hooks (GPU box)
docs/infra.md        compute layout, AWS choices, costs, cost hygiene
```

## Quick start

1. **Policy box.** See [`server/README.md`](server/README.md).
2. **Sim box.** See [`docs/infra.md`](docs/infra.md#sim-box-setup-ubuntu-2204-nvidia-driver--535). In short:
   ```bash
   uv sync && source .venv/bin/activate
   uvx hf download owhan/DROID-sim-environments --repo-type dataset --local-dir assets
   python scripts/run_rollouts.py --exp-name smoke --scene 1 --episodes 1 --max-steps 120
   ```
3. **Analysis.**
   `python scripts/compute_features.py runs/smoke --out runs/smoke/features.csv`

## Experiment recipes (proposal blocks)

| Block | Command sketch |
|---|---|
| A1 dose-response | `--modifier {slower,much_slower,faster,...} --episodes 50`, one run per modifier and scene |
| B1 noise variance | keep the same scene and instruction, vary `--base-seed`; the server logs ε_o and ε_a per chunk |
| C1 probes, behaviour-labelled | no modifier, many seeds, server started with `--no-enable-dit-cache` |
| C1 probes, prompt-contrast | same seeds with and without `--modifier` (paired by `--base-seed`) |
| D3 mid-episode steer | `--modifier slower --modifier-from-step 150` |
| Stock baseline | `--noise fixed` (seed 1140, set by `--fixed-noise-seed`), or `--no-instrumented` against upstream / vLLM-Omni |

## Status

- The env, client protocol, recorder and features were checked locally with a fake
  policy. Nothing has run against Isaac Sim or a GPU yet.
- `server/dreamzero_instrumented.py` was written against upstream DreamZero source
  and is untested on a GPU. Run its `--self-test` first, and check the open
  questions in `server/README.md`.
- Success is a final-pose heuristic (the scenes have no success term). Check it
  against videos.
