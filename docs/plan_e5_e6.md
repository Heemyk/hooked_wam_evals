# Plan: E5 (probes), E6 (inversion), data at scale, more environments

Written 2026-12-24, after E1 (X5), the modifier screen (X6) and E4 closed loop (X8).
Results and hypotheses live in `docs/experiment_log.md`; this file is the plan and its reasons.

## Where we stand (what the plan has to respect)

1. **Language reaches actions almost only through the imagined video** (X6 clamping: 0.03–0.04 of
   seed spread remains). Probes should look at video tokens as well as action tokens, and the
   E3 clamp test is already answered in open loop.
2. **Manner modifiers barely change behaviour** (X6 per chunk: millimetres; X8 closed loop: no
   directional effect for w ≤ 10). This matches the thesis' RQ1 hypothesis. Consequence for
   probing: *read* probes (is the word represented?) can work even if behaviour doesn't change,
   but *write* probes need behaviour that actually varies. Natural seed-to-seed variation gives
   that (X8 baseline lift ranges 0–30 cm across episodes), and so would modifiers that change
   *where* rather than *how*.
3. **Strength 1 breaks the task** (X5: 20% vs 73%). The agenda's E5 transfer test (train at 5,
   test at 1 and 7) is still meaningful, but at strength 1 the states themselves differ.
4. **A prompt change resets DreamZero's history** (upstream resets `current_start_frame` when the
   text changes). Prompt-contrast at a mid-episode state means replaying that episode's history
   under each prompt, or running closed loop with the prompt from the start.
5. **Renders are not repeatable** (X4r). Closed-loop pairs share seeds, not pixels.
6. **Every closed-loop chunk already records pooled activations** (cond branch; mean over video,
   action and state tokens per block and executed DiT step; fp16), the exact noise, and the
   imagined video latents: `$DZ_LOGS/<sweep>/<session>/chunk_XXXX.npz`, linked from each
   episode's `chunks.jsonl` (`debug.record_path`). E1 + X8 = 465 episodes ≈ 26,000 chunks are
   already a behaviour-labelled activation dataset. (Note: in X8 the recorded branch has the base
   prompt; the modifier was only in the unrecorded E4 branch.)
7. **Sampler facts for E6**: 16-step FlowUniPC multistep (shift 5); the model is evaluated only at
   a fixed subset of steps (`dit_step_mask`, set by NUM_DIT_STEPS) and velocities are reused in
   between; video guidance is CFG, actions use the conditional velocity; video ends fully
   denoised (`decouple_inference_noise` off). The final video latents and both noises are logged.

## E5: is the modifier linearly readable, where, and does it depend on guidance?

Agenda wording: probes for a modifier vs none at each block and step, trained at strength 5,
tested at 1 and 7. Falsified if held-out accuracy is at chance at every block (not encoded) or
drops to chance at other strengths (guidance-dependent).

**A correction to that falsifier.** Any change to the text is decodable somewhere, because every
block cross-attends to the prompt. "Above chance" proves nothing. The null is the *neutral
control*: how well can a probe tell "now" from no modifier? Semantic encoding needs more than
that: transfer across paraphrases (train on "lifting it high above the table", test on "raise it
high in the air"), opposites on opposite sides (high vs low), and a direction that also predicts
*realised* behaviour (write).

### E5a: which blocks matter (pooled activations) — three stages, cheapest first

**Stage 0, existing data (no GPU).** On E1 + X8 records (CPU job on the cluster, reading
`$DZ_LOGS` in place):
- *Write probes:* per (block, step, token type), ridge regression from the chunk's pooled
  activation to the behaviour it is about to produce: planned lift, lateral offset, joint step
  (from the chunk's action output), and episode outcome (placed or not). Grouped cross-validation
  by (scene, seed), plus leave-one-scene-out. Report R² per block and step.
- *Strength probe:* E1 has strengths 1/3/5/7 under the same prompt: how decodable is the
  guidance strength itself, per block? (Tells us how much guidance reshapes activations, which is
  the mechanism behind the transfer test.)
- Output: a block × step heat map per target. Picks candidate blocks.

**Stage 1, prompt-contrast closed loop (X9, ~75 GPU-h).** Closed loop with the modifier written
into the prompt from step 0 (history-consistent activations, plus realised behaviour for every
chunk):
- Prompts (one set, designed for probes; each has a behaviour metric):
  - none; neutral "now"; neutral 2 "please" (two nulls)
  - lift high / keep low, each with one paraphrase
  - from the left / from the right, each with one paraphrase
  - slowly / quickly (kept as the known non-directional case)
  - gently (body; contact speed)
  - **place it on the left / right side of the <target>** (where-edits: change the goal location,
    so realised behaviour varies strongly; metric = final object offset from the target centre)
- Strength 5: all 16 prompts × 3 scenes × 10 seeds = 480 episodes.
  Strengths 1 and 7: none, now, lift high, keep low, left side of target, right side of target ×
  3 scenes × 5 seeds = 180 episodes.
- Record activations every 2nd chunk to halve storage (~100 GB at ~6 MB per chunk).
- Analysis: per (block, step, token type) logistic probes for each modifier vs none, the neutral
  floor, paraphrase transfer, opposite separation, strength transfer (train 5 → test 1, 7), and
  read-write alignment (angle between the read direction and the Stage 0 write direction).

**Stage 2, full activations at the chosen blocks (E5b).** Server options to record only chosen
blocks and steps, with full action tokens (24 × 5120) and video tokens pooled to a coarse grid
per camera tile and latent frame (≈ 96 tokens instead of ~1,760; full video tokens for a 5%
subset). Then the big, varied dataset: more scenes (below), more seeds, the prompt set above
plus intensity words ("slightly", "much") for geometry (C2).

### Storage and retention
- Netscratch is purged (files untouched for 90 days are deleted). Keep raw records there while
  working; copy reduced datasets (probe-ready arrays, features, summaries, chosen videos) to
  lab storage (`$LAB/results`).
- Budget: ~6 MB per recorded chunk pooled; E5b full action tokens add ~0.25 MB per block-step;
  coarse video grids ~1 MB per block-step.

## E6: is the sampler invertible enough for flow reversal?

Agenda wording: invert recorded chunks with the guided velocity and regenerate, at strengths 5
and 1. Falsified if the round-trip action error exceeds the seed-to-seed spread.

**Method (one server request does the whole round trip, history restored between passes):**
1. Forward pass from known noise ε (we control and log it) → final latents (x₁, a₁).
2. Inverse pass: integrate the guided velocity from (x₁, a₁) back to noise, Euler, all 16 steps,
   no step skipping → ε̂.
3. Regenerate from ε̂ → (x₁′, a₁′).

**Variants:**
- A. Production sampler for passes 1 and 3 (UniPC + step mask): can we find noise that reproduces
  a chunk *under the real policy*?
- B. Full-step Euler for all three passes: the best case for flow reversal.
- C. B plus a few fixed-point refinement iterations (ε̂ ← ε̂ − (forward(ε̂) − x₁)): how far
  cheap correction gets.
- Strength 5 and 1. Also measure how far Euler-16 is from production on the same noise
  (is Euler a faithful stand-in?).

**Metrics:** action round-trip error vs seed-to-seed action distance at the same state; ε̂ vs
ε (cosine, norm ratio, typicality: norm close to √dim, spectral flatness); video latent error.

**Data:** 48 states (4 phases × 3 scenes × 4 seeds), the same states as X6. Cost ≈ 3 passes ×
16 steps × 2 branches ≈ 10× a normal query ≈ 25 s each; ~400 queries ≈ 3 node-hours.

**Engineering:** an `invert` control in the server that swaps in an Euler scheduler (forward or
reversed sigmas) and an all-True step mask for the duration of the request, injects (x₁, a₁) as
the "noise", and restores the session snapshot between passes. Tested first with an exactness
check: Euler forward twice from the same ε must match, and inversion of a 1-step toy must be exact.

## More environments

| Option | What | Fit | Effort |
|---|---|---|---|
| Current 3 scenes (owhan/DROID-sim-environments) | cube→bowl, can→mug, banana→bin | working | none |
| Randomise the current scenes | object poses, distractors, lighting per seed | cheap diversity, same pipeline | low |
| **RoboLab-120** (NVlabs, RSS 2026) | 120 language-specified tabletop tasks on a DROID Franka, Isaac Lab; extras for Isaac Sim 5.0/5.1/6.0 | many tasks and objects; language-indexed; closest to our Isaac 6.3 stack | medium (port 6.0 → 6.3, camera/action contract) |
| **PolaRiS** (same author as our sim-evals base) | 6 DROID real-to-sim scenes (FoodBussing, PanClean, MoveLatteCup, OrganizeTools, TapeIntoContainer, BlockStackKitchen); Gaussian-splat rendering | realistic visuals; but Isaac Sim 5.1 + splats on Blackwell untested; a later paper disputes its real correlation | medium–high |
| IsaacLab-Arena | ships a DreamZero client example and RoboLab tasks | alternative harness for RoboLab | medium |

Recommendation: randomise the current scenes first (days, not weeks), then RoboLab-120 for
breadth. PolaRiS after, for visual realism.

## Suggestions beyond the agenda (from the thesis)

- **Lead with natural variation for write directions.** Since modifiers barely move behaviour,
  the thesis' "behaviour-labelled data" (base rollouts labelled by realised behaviour) is the
  main source of write directions. E1 + X8 already provide it.
- **Use where/what edits for steering demos.** Thesis RQ1 predicts world and goal steers work and
  body steers don't; X1's alternative goal moved actions strongly. Steering methods (E4, later
  activation addition) need a modifier that the model acts on.
- **Cheap B1 (noise variance split):** at fixed states, vary video noise with action noise fixed
  and vice versa (open loop, logged noise). Answers "where does behavioural variance come from"
  and bounds every noise-steering method (thesis RQ2). A few node-hours.
- **Leak control (thesis §Data):** label activations by realised behaviour, and include episodes
  where prompt and behaviour disagree (plenty: modifiers mostly don't act).
- **Probing the E4 branch:** X8 shows lift high only works at w = 15. Recording the E4 branch's
  activations would show whether the modifier's representation changes with w before behaviour
  does.

## Order of work

1. Stage 0 block analysis on E1 + X8 (CPU, existing data). In parallel: implement E6 server mode.
2. X9 prompt-contrast closed loop (E5a stage 1), ~75 GPU-h.
3. E6 run (~3 node-hours) once the server mode passes its exactness checks.
4. E5a stage 1 analysis → choose blocks → E5b server options.
5. Scene randomisation; RoboLab port; then the large E5b dataset across environments.
