# E1–E3 open-loop screen (2026-12-21)

**Question:** which of the E1–E3 interventions change DreamZero's actions at all, and are any worth closed-loop rollouts?

**Setup**
- Serving: 2× H100, frozen config. The startup check matched (`bc96ee390b9f`), so results are reproducible across boots.
- States: 6 recorded states from one successful scene-1 episode (`runs/bench-2xh100/20261215-173805/ep_0000`), at chunk indices 0, 6, 11, 13, 16, 20. These cover approach, grasp, lift, carry and release.
- Seeds: 5 seeds per state.
- Conditions: 9 per state and seed, 270 queries in total, about 10 GPU-minutes.
- Session handling: every query starts a fresh server session. That is the regime right after a prompt change, where upstream drops its frame history anyway.
- Pairing: all conditions at one (state, seed) share the same noise, so condition differences are paired.

Script: `scripts/screen_open_loop.py`. Analysis: `scripts/analyze_screen.py` (the output is `summary.md`).

| Condition | Prompt | Guidance strength | Video |
|---|---|---|---|
| base_w5 (reference) | put the cube in the bowl | 5 (default) | free; also recorded as the plan to clamp to |
| base_w1, base_w3, base_w7 | same | 1, 3, 7 | free |
| alt_w5 | move the bowl to the left | 5 | free |
| alt_w5_clamped | move the bowl to the left | 5 | clamped to base_w5's plan |
| slow_w5, slow_w1 | put the cube in the bowl slowly | 5, 1 | free |
| slow_w5_clamped | put the cube in the bowl slowly | 5 | clamped to base_w5's plan |

"Clamped" means that at every denoising step the server feeds the video latents recorded for base_w5 at the same timestep, so only the action stream sees the new prompt directly.

## Results

The effect is the paired action difference over the 8 executed steps (RMS over the 7 arm joints, in radians), divided by the difference that changing only the noise seed produces at the same state.

| Comparison | Effect ÷ seed effect | Raw |
|---|---|---|
| E1 strength 1 vs 5 | 0.93 | 0.035 rad |
| E1 strength 3 vs 5 | 0.51 | 0.019 rad |
| E1 strength 7 vs 5 | 0.49 | 0.018 rad |
| E2 other goal prompt, video free | **1.99** | 0.064 rad |
| E2 other goal prompt, video clamped | **0.03** | 0.001 rad |
| E3 "slowly", speed change at strength 5 | 0.01 | −0.007 rad/s |
| E3 "slowly", speed change at strength 1 | −0.05 | −0.012 rad/s |
| E3 "slowly", speed change, clamped | −0.01 | −0.000 rad/s |

**Conditional vs negative action velocity (E2, second part).** DreamZero computes an action velocity under the negative prompt and then discards it. That velocity differs from the conditional one by about 4–5% in relative norm, in every condition (see `summary.md`).

## Takeaways

1. **Language reaches the actions almost entirely through the imagined video.** A different goal moves the actions by about 2× the seed effect. Clamp the video to the original plan and the effect drops about 60×, to near zero. The direct text-to-action cross-attention path contributes very little.
2. **Guidance strength moves the actions moderately.** Strength 1 vs 5 is about one seed effect; 3 and 7 are each about half. This is worth checking in closed loop.
3. **"Slowly" does nothing measurable to planned speed** at any strength, with or without clamping. Closed-loop runs of E3 are unlikely to show anything without a stronger intervention (for example E4's extra guidance branch).

**Caveat:** open loop only. Closed-loop effects can compound over steps or wash out.

## Files
- `results.jsonl`: one row per query, with its condition, the server debug output and the path of its server-side record.
- `actions.npz`: the returned 24×8 action chunk per query, keyed like `results.jsonl`'s `key`.
- Activations: pooled per-block activations for every query are on the Modal volume under `dz_logs/screen-<key>/`.
