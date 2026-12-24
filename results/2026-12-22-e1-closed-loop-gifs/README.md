# E1 closed loop: guidance strength 5 vs 1 (2026-12-22)

This follows up the open-loop screen (`../2026-12-21-e1e3-open-loop-screen`). There, strength 1 vs 5 changed actions by about one seed's worth, so this run checks it in closed loop.

**Setup**
- Scene 1 ("put the cube in the bowl"), seeds 0 and 1.
- Each seed was run at strength 5 and at strength 1. The two episodes of a seed share the sim seed and all policy noise, so they are paired.
- Each episode was capped at 240 steps (16 s) for credit reasons. It also stopped 30 steps (2 s) after the success check first passed.
- Serving: 1× H100 (`serve_1gpu`). Its startup check gave the same hash as the frozen 2× H100 config.

Command:
`run_rollouts.py --scene 1 --episodes 2 --cfg-scales 5 1 --max-steps 240`

| Seed | Strength | Success | First success step | Final cube–bowl distance |
|---|---|---|---|---|
| 0 | 5 | yes | 128 (8.5 s) | 3.3 cm |
| 0 | 1 | no | – | 24.3 cm |
| 1 | 5 | yes | 119 (7.9 s) | 4.4 cm |
| 1 | 1 | no | – | 25.2 cm |

At strength 1 the robot reaches and grabs the cube, but never carries it to the bowl (see `strength1_seed0_t4_8_16s.png`).

**Caveats**
- n = 2 seeds and one scene.
- Episodes are capped at 16 s, while the env allows 30 s, so strength 1 might still succeed later.
- The success check is the lenient final-pose heuristic.

This is a demo, not a success-rate estimate. It does agree with the open-loop result: guidance strength matters for behaviour.

**GIFs**
- `compare_seed0.gif` and `compare_seed1.gif`: exterior camera, strength 5 on top and strength 1 below. A shorter episode holds its last frame.
- `episodes/ep_000k/episode.gif`: all 3 cameras for each episode; `gifs.md` lists them.
- Full videos and recordings (mp4, `steps.npz`, `chunks.npz`) are in `runs/e1-closed-gif/20261222-050835/`, which is local and not in git.
