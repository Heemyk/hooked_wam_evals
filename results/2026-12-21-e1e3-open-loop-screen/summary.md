# Open-loop screen: 270 queries, states (chunk index) [0, 6, 11, 13, 16, 20], seeds [0, 1, 2, 3, 4]

Effects are paired by seed and divided by the seed-to-seed spread of the reference condition at the same state (dist: mean pairwise RMS; speed: SD across seeds). |ratio| < ~0.5: within noise; > ~1: at least as large as changing the noise.

| Comparison | effect / seed spread (mean over states) | per state | raw effect |
|---|---|---|---|
| E1 strength 1 vs 5 | +0.93 | +0.91 +0.95 +0.84 +1.16 +0.90 +0.81 | +0.0347 rad RMS |
| E1 strength 3 vs 5 | +0.51 | +0.52 +0.55 +0.42 +0.54 +0.65 +0.35 | +0.0191 rad RMS |
| E1 strength 7 vs 5 | +0.49 | +0.57 +0.40 +0.47 +0.39 +0.36 +0.74 | +0.0175 rad RMS |
| E2 other prompt, free | +1.99 | +2.36 +2.85 +3.12 +0.84 +0.95 +1.84 | +0.0639 rad RMS |
| E2 other prompt, video clamped | +0.03 | +0.02 +0.04 +0.04 +0.04 +0.02 +0.03 | +0.0011 rad RMS |
| E3 'slowly' speed change, strength 5 | +0.01 | -0.67 -0.37 -0.09 +0.00 +0.74 +0.46 | -0.0066 rad/s |
| E3 'slowly' speed change, strength 1 | -0.05 | -0.51 +0.06 +0.20 -0.33 -0.17 +0.43 | -0.0116 rad/s |
| E3 'slowly' speed change, video clamped | -0.01 | -0.00 -0.03 +0.00 -0.01 -0.00 -0.01 | -0.0003 rad/s |

Gap between the action velocity predicted with the prompt and with the negative prompt (computed by DreamZero, then discarded for actions): 0 = language doesn't move actions.

| Condition | mean conditional-vs-negative action gap (relative) |
|---|---|
| alt_w5 | 0.056 |
| alt_w5_clamped | 0.045 |
| base_w1 | 0.047 |
| base_w3 | 0.045 |
| base_w5 | 0.043 |
| base_w7 | 0.041 |
| slow_w1 | 0.044 |
| slow_w5 | 0.040 |
| slow_w5_clamped | 0.040 |

Clamped replay steps without a reference latent (DiT-cache mismatch): 0