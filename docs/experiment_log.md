# Experiment log

A running record of what we believe, what we ran to test it, and whether each result can be
trusted. Newest entries go at the top of each section. When code, the metric or the setup
changes, revisit every result it touches and say so here: a result is only as good as the
version of the pipeline that produced it.

How to read a run entry:
- **Question / hypothesis**: in plain English, with what would prove it wrong.
- **What ran**: enough to rerun it (sweep spec, jobs, code state).
- **Result**: the numbers that matter.
- **Trust**: why we think it is right, what could make it wrong, and what it does *not* show.
- **Status**: current / superseded / needs rerun.

## Standing hypotheses

These come from the 15 Dec agenda (E1–E6), reworded and tightened as we learn.

**H1 (guidance strength changes behaviour, not just the imagined video).** If we change
DreamZero's text guidance strength (default 5) and nothing else, the robot's behaviour (success,
speed, path, lift height) changes by more than seed-to-seed noise.
*Wrong if:* strength 1 and strength 5 give the same success and behaviour within the spread across
seeds, in closed loop. *Then:* probing can run at strength 1 (half the compute).

**H2 (language reaches actions mostly through the imagined video).** A prompt change moves the
actions; holding the imagined video fixed (clamping) removes most of that change.
*Wrong if:* with the video clamped, a different prompt still moves the actions by about as much as
without clamping. *Current evidence:* supports H2 in open loop (X1), for one alternative goal prompt.

**H3 (a manner modifier acts through the video, not directly on actions).** For a modifier that
works at all, its effect largely disappears when the video is clamped to the unmodified plan.
*Wrong if:* the modifier's effect on its own metric survives clamping at similar size.
*Precondition:* the modifier must have an effect to begin with. "Slowly" had none in X1, so H3 is
untested; it needs a modifier that works (lift height or approach side are the candidates).

**H4 (modifier-only guidance steers continuously).** Adding w·(v_{l+mod} − v_l) to the video
velocity moves the modifier's metric monotonically with w, before success collapses.
*Wrong if:* the metric is not monotone in w over the range where success stays within 10 points
of baseline, or success falls by more than 10 points before the metric moves 0.5 SD.
*Note:* w = 5 is the same as simply writing the modifier into the prompt (at strength 5), so w
must be sampled densely in single digits around 5 and then further out (e.g. 10–25), plus negative
w (which should push the opposite way, the same as the opposite modifier).

**H5 (opposite modifiers are opposite).** "Lift it high" and "keep it low" (and left/right,
slowly/quickly) move their metric in opposite directions from the unmodified baseline.
*Wrong if:* both move it the same way (then the effect is "any edit to the prompt", which the
"neutral" control also measures).

## Metrics (as of 2026-12-23)

Defined in `src/sim_evals/features.py`, validated against videos of the three validation episodes.
- **Success** (`src/sim_evals/tasks.py`): the object is released (gripper open), inside the
  receptacle's opening, and its bottom is at least 0.5 cm below the rim, held for 1 s. `success_strict`
  also needs the object's centre below the rim. First success step = start of the first such 1 s.
- **Lift height**: highest the object rises while carried, above its height at grasp.
- **Approach side**: sideways deviation of the fingertip point's path from the straight line to
  the object; positive = left of the direction of travel. Also which side of the object the last
  10 cm come from.
- **Speed**: mean commanded joint step per control tick. The arm tracks commanded joint positions,
  so the model can only change speed by spacing its waypoints differently; this measures exactly that.

## Runs

### X6: open-loop modifier screen (2026-12-23) — running; interim at 12/48 units
- **Question:** which modifiers move the planned actions, in their own direction, under (a) the
  modifier in the prompt at strengths 1–10, (b) E4 modifier-only guidance w = −5…25 (video, and
  video + actions), (c) the modifier with the video clamped to the base plan? Tests H2–H5 cheaply
  and picks what goes to closed loop (X7, X8).
- **What ran:** `sweeps/x6_modifier_screen.toml`, job 4561218 (8 tasks), 4 recorded states per
  validation episode (3 scenes) × 4 seeds, 174 queries per (state, seed). Tasks 1–2 died waiting
  for their servers (8 checkpoint loads at once took >10 min; client wait raised to 30 min) and
  were rerun as 4563199. Analysis: `scripts/analyze_modifier_screen.py`.
- **Built-in exactness:** E4 at w = 0 and base clamped to its own plan equal base at strength 5 in
  48/48 queries.
- **Interim (31 of 48 units; scale = seed spread, so 1.0 = as big as changing the noise).**
  The 12-unit reading below is superseded.
  - **Clamping:** with the video clamped to the base plan, each modifier's action change is
    0.04 of seed spread (0.35–0.70 unclamped). Language reaches the actions almost only through
    the imagined video. Supports the mechanism behind H2/H3.
  - **Approach side, best so far.** E4 on video with "from the left" moves the planned path left
    in a clean dose-response: +0.09, 0.06, 0.21, 0.24, 0.36, 0.44, 0.50, 0.57, 0.90 for
    w = 1…15, and slightly the other way at w = −5. The alternative phrasing agrees (+0.30 at 5,
    +0.47 at 10). "From the right" is weaker and only goes right at w ≥ 10 (−0.7 to −1.45, noisy).
    H4 is supported for "left"; H5 is only partly supported (left and right are asymmetric).
  - **Speed fails H5,** as predicted (speed is set downstream by IK/controller limits). "Slowly"
    and "quickly" both *raise* the planned joint step under E4 video+actions (+2.0/+1.9 at
    w = 5; +6.3/+5.6 at w = 10). It is a generic "bigger moves" effect, not a semantic one. Keep
    speed only as a contrast.
  - **Lift: unclear.** Large positive values at big w for "lift high" (+3.3 at w = 15) but s.e. ~2,
    and "keep low (alt)" and "keep low" under video+actions go *up* too. A few states dominate,
    and the chunk's lift metric depends on the phase (before or after the grasp). Needs a
    breakdown by phase and robust statistics before deciding.
  - **Neutral control:** "now" changes the actions as much as the real modifiers do (0.40 at
    w = 5, 1.07 at w = 25). The *size* of the change says nothing; only the *direction* on each
    modifier's own metric counts.
  - **Plain prompt (modifier written in, any strength):** small effects, left and right both
    slightly positive, so not directional. E4 isolates the modifier better than prompting.
  - Status: interim; final reading when all 48 units are in.

### X4c: control exactness with identical recorded inputs (2026-12-23) — PASSED
- **Question:** with identical inputs, do the controls reproduce the plain run bit for bit when
  they should? Replays the recorded inputs of `validate/s1-none-w5-seed000` chunk by chunk
  (10 chunks, sessions carry history) under: plain twice; clamped to its own plan; E4 at w = 0;
  E4 at w = 0 with lift_high as the third-branch prompt.
- **What ran:** `sweeps/check_controls.toml` (`scripts/check_controls.py`), job 4561214, 9 min.
- **Result:** all five identical to plain (max |Δaction| = 0 on every chunk). Startup hash matched.
- **Why I trust it:** it uses the same client code path as the sweeps (sessions, snapshot/restore,
  record/replay, the E4 third branch with its own KV caches across chunks). Exact equality, no
  tolerance. It cannot show that E4 at w ≠ 0 does what the formula says; that rests on the code
  (the cond output is rewritten as cond + (w/s)(mod − cond)). The ratio we log does vary sensibly
  (0 at w = 0, ~0.45–0.47 at w = 10).
- **Status:** current. Rerun after any change to server/dreamzero_instrumented.py or the client.
  The X6 screen also checks this per state (E4 w = 0 and base-clamped must equal base, every unit).

### X4r: does the renderer repeat itself? (2026-12-23) — NO
- **Question:** same scene, same state after reset: same pixels?
- **What ran:** `scripts/render_determinism.py` (`probe_rtx PROBE=render`), job 4561217, scene 1,
  4 resets, robot held still 5 steps.
- **Result:** default settings (DLSS, DL denoiser on): images differ every time, mean |Δ| 0.4–0.9
  grey levels, max 75–89. With antialiasing/DLSS/denoiser off: worse (2–5 mean, max ~130); the
  denoiser was hiding the ray tracer's random sampling, which the filters do not cause.
- **Conclusion:** keep default render settings. Closed-loop pairs share the sim seed and policy
  noise, never identical pixels. Every closed-loop comparison is therefore statistical: replicate
  spread is real noise and the paired differences include it. Exactness is tested only open loop
  (X4c, X6).

### X4: closed-loop mechanics run for clamp arm and E4 (2026-12-23) — done; exactness part invalid
- **Question:** do the new controls run, and reproduce the plain episode exactly when they should
  (clamp to own plan; E4 at w = 0)?
- **What ran:** `sweeps/mechanics.toml`, job 4557574, scene 1, seed 0, 150 steps, 7 conditions.
- **Result:** everything ran (no crashes); startup hash matched. But *every* condition differed
  from plain from the first step, including the ones that must be identical.
- **Why (found by checking the inputs):** the camera images sent at the first query already
  differed between episodes with the same seed and joint state (mean 0.5–4 grey levels, max ~70).
  **The RTX renderer does not give identical pixels on repeated resets.** So closed loop can't test
  exactness → replaced by X4c (recorded inputs) and X4r (renderer).
- **Consequence for every closed-loop result:** "paired" episodes share the sim seed and policy
  noise, not identical pixels. Paired differences include render noise. Not a bias, but extra
  variance; it also means a condition's own replicate spread is not zero. If X4r finds settings
  that make renders repeat, use them for all closed-loop sweeps.
- **Costs measured:** plain 2.4 s per query on 2× RTX PRO 6000; E4 4.6 s (third pass on both
  GPUs); clamp arm 6.0–6.3 s (two queries plus snapshot restores). E4 at w = 10: the modifier-only
  video direction is ~45% of the size of the text-guidance direction (a strong push).

### X3: closed-loop validation on Kempner, Isaac Sim 6 (2026-12-23) — current
- **Question:** does the full loop work on the new stack, in all three scenes?
- **What ran:** `sweeps/validate.toml`, one 450-step episode per scene at strength 5. Jobs 4533670
  (scene 1), 4552105 (scene 2), 4552593 (scene 3). RTX PRO 6000, startup hash `6792cf052dff` matched.
- **Result:** all three placed the object (new rule): cube in bowl, can into mug (8 mm deep, so not
  "strict"), banana in bin. About 220 s per episode.
- **Trust:** checked by eye on the videos. One episode per scene says the pipeline works, nothing
  about rates.
- **What it exposed:** (1) the old success heuristic fired while the object was still in the
  gripper above the target (it had no upper height bound), so first-success times were 50–150
  steps early; replaced by the placement rule above. (2) scene 3's bin is named
  `small_KLT_visual_collision`, so the old check crashed. (3) node holygpu7c2313 has a GPU with
  uncorrectable ECC errors (sweeps now check and skip it).

### X2: closed-loop strength 5 vs 1, scene 1, 2 seeds (2026-12-22, Modal + AWS) — needs rescoring, superseded
- **Result reported then:** strength 5 succeeded in both seeds, strength 1 failed both within 16 s.
- **Trust:** weak. Success came from the old heuristic (see X3), and episodes stopped 30 steps
  after it fired, so a "success" may have been the cube carried over the bowl. Two seeds, one scene,
  Isaac Sim 5 on H100 serving (different numerics from RTX). The GIFs are still a fair picture of
  the behaviour. Superseded by the E1 sweep.

### X1: open-loop screen of E1–E3 (2026-12-21, Modal 2xH100) — current, but narrow
- **Question:** which interventions change DreamZero's actions at all, at a fixed recorded state?
- **What ran:** 270 queries: 6 states from one scene-1 episode × 5 seeds × 9 conditions.
  `results/2026-12-21-e1e3-open-loop-screen/`.
- **Result:** another goal prompt moved actions ~2× a seed change; with the video clamped, ~0.03×.
  Strength 1 vs 5 moved actions ~0.9× a seed change. "Slowly" changed planned speed by ~0.
- **Trust:** the comparisons are paired and the server was bit-reproducible. But: one scene, one
  episode's states, open loop (8 executed steps), one alternative prompt, and **one modifier**.
- **What it does not show:** that modifiers in general do nothing at strength 5. "Slowly" may just
  be a poor modifier: speed is set by waypoint spacing, which a video model may not tie to the word.
  Lift height and approach side are visible in the imagined video and are better candidates.
  → **Rerun systematically with every modifier (X6).**

## Plan (in order)

- **X5 E1 closed loop:** strengths 1, 3, 5, 7 with no modifier, 3 scenes × 10 seeds. Tests H1.
  `sweeps/e1_strength.toml`, queued as job 4564429 (starts when the screen frees GPUs).
- **X6 open-loop modifier screen (systematic rerun of X1):** every modifier pair (lift height,
  approach side, speed) in two phrasings, plus the neutral control, at recorded states from all
  three scenes. Arms: the modifier in the prompt at strengths 1, 3, 4, 5, 6, 7, 10; E4 modifier-only
  guidance at w = −5, 0, 1, 2, 3, 4, 5, 6, 7, 10, 15, 25; and clamped at 5. Measures the action change
  relative to seed spread, and each modifier's own metric on the planned chunk (forward kinematics).
  Picks which modifiers and which w range deserve closed-loop rollouts. Tests H3–H5 cheaply.
- **X7 E3 closed loop:** the modifiers that pass X6, at strengths 5 and 1, and clamped at 5 (plus
  "none, clamped" as the paired control).
- **X8 E4 closed loop:** passing modifiers over the w range X6 suggests, video-only and video+actions.

## Open issues to revisit

- **Which way is "left"?** The approach metric uses left of the direction of travel. The model's
  idea of "left" may follow a camera. The sign test (left vs right move it oppositely) doesn't
  depend on the convention, but interpreting the direction does.
- **Plausibility at large w.** Large E4 weights may produce implausible imagined video. Track the
  E4 ratio |v_{l+mod} − v_l| / |v_l − v_neg| logged per step, and decode some imagined frames.
- **Strength 1 and success.** If strength 1 fails at grasping (X2 hinted so), E3's "strength 1" arm
  measures a different behaviour, not just a weaker modifier. Check E1 first.
