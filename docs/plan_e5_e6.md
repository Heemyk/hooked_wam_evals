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

## Ideas from the literature (2026-12-24)

Full per-paper notes are in `docs/literature.md`, which covers the thesis references plus recent WAM work found while searching. What changes for this plan:

**Prior results that reframe ours.**
- **LoRN (arXiv 2611.23628)** already measured B1 on DreamZero-14B. Actions are several times more sensitive to video noise than to action noise. Video-noise RL steering lifts RoboLab success by 18–45 points; DSRL on action noise adds about 7. DreamZero tolerates noise norms of 0.1–1.2× typical. B1 becomes a replication in our scenes. E6's norm-ratio check is a weak plausibility test for this model, so add StressDream's isotropy and spectral-whiteness tests on inverted noise.
- **"How do WAMs use their imagined futures?" (NeurIPS 2026)** and **WA-LQR (arXiv 2607.14943)** do our E5 → steering program on Cosmos 3, Cosmos-Policy, DiT4DiT and LingBot-VA, not DreamZero:
  - donor futures redirect Cosmos 3 actions, and 83–88% of that runs through future-token K/V;
  - linear separability (top-3 PCs + SVM) predicts steerability;
  - contrastive ActAdd and LQR steering gain up to +41% robustness.

  Our distinct contribution is *semantic modifiers and behaviour style* on a *14B autoregressive WAM with real-frame KV replacement*.
- **Fast-WAM (arXiv 2603.16666)** is the counter-hypothesis: for its architecture, test-time imagination barely matters; video co-training does.

**Method changes for E5.**
1. **Leakage is the main threat (CVG, arXiv 2605.14988).** The prompt enters every block through cross-attention, so decoding "modifier vs none" is trivially possible. Lead with:
   - (a) behaviour-from-activations under a fixed prompt (natural variation);
   - (b) transfer to paraphrases and held-out modifiers, using an anchoring-style retrieval probe (linear heads from pooled tokens into a frozen text-embedding space, InfoNCE, Recall@1 on held-out modifiers);
   - (c) wrong-label controls.
2. **Add a top-3-PC linear-SVM hinge loss** per site to `probe_blocks.py fit`, comparable with WA-LQR's separability numbers.
3. **Report both maps.** Readable-where (probe/SPCA spectrum per block) and writable-where (write sweep). REINS and the physics-CAV paper both find information rises with depth but writing works only at mid-depth (~50%).
4. **Score with CMI.** Compute ReSteer's I(A; L | S) per state and phase from X6 (KDE over actions under each prompt). It is a principled replacement for "seed-spread units" and says where a probe *should* find usable modifier information.

**New experiments**, numbered after X11. The full table with costs is at the end of `docs/literature.md`.
- **X12:** empty-prompt and counterfactual-prompt controls (CAG). How much does language matter at all in our scenes? The cheapest missing control.
- **X12b:** subtask prompt sequence, LFP-style (each change resets DreamZero's history).
- **X13:** REINS-style activation addition. Use SPCA, diff-in-means and probe-weight directions from existing pooled activations. Add at a mid block, first half of steps, on both CFG ranks, with per-channel norm preservation and λ from activation scale. Needs an add-vector option in `ChunkControl`.
- **X14:** FK / best-of-N over seeds with an x̂0-action reward (e.g. TCP height). Stays on-manifold, in contrast to the keep_low collapse under guidance.
- **X15:** an E5 `placed` probe as a value function for best-of-N (Cosmos-Policy-style planning).
- **X16:** manifold steering along splines through activation centroids binned by realised behaviour (Goodfire).
- **X17:** visual-context steering: prefill history from a "lift high" episode, or draw a marker on the conditioning frame (GR00T 2's visual steering, here without mid-training).
- **X18:** imagined-future donor swap on DreamZero, the highest-value new item. Clamp the video stream to a stored latent from another rollout while actions denoise (extends E6 `inject`). Run with a Fast-WAM control (video kept at high noise) and report the shift by phase (ProWAM predicts approach > carry).
- **X19:** Robometer preference scoring of existing rollout videos as a modifier-agnostic instruction-following metric.
- **X20:** CMI by phase from X6 (CPU).

**Framing points for the thesis.**
- Our absolute success rates come from DreamZero *without* sim co-training (PolaRiS needs co-training for real-to-sim correlation), so only paired, relative claims are safe.
- DreamZero erases imagined-video edits every chunk, because real frames replace predictions in the KV cache. Steering must be applied every chunk, and persistence should be measured RolloutFaith-style.

## Order of work

1. Stage 0 block analysis on E1 + X8 (CPU, existing data). In parallel: implement E6 server mode.
2. X9 prompt-contrast closed loop (E5a stage 1), ~75 GPU-h.
3. E6 run (~3 node-hours) once the server mode passes its exactness checks. Add typical-set tests (isotropy, spectral) to `analyze_inversion.py`.
4. Free analyses on existing data: X20 (CMI by phase), SPCA spectra per block, 3-PC SVM separability.
5. X12 (empty/counterfactual prompt), about 2 GPU-h. Run early: it sets the scale for every modifier effect.
6. E5a stage 1 analysis with leak controls and the retrieval probe → choose blocks → E5b server options. These should include cross-attention maps for object tokens and an add-vector hook (X13) and a video-clamp option (X18) in the same server change.
7. X18 donor swap and X13 activation addition, the two central causal tests.
8. Scene randomisation; RoboLab port (LoRN's DreamZero-14B RoboLab base rates are a sanity target); then the large E5b dataset across environments.
9. X14/X15/X16/X17/X19 as time allows.
