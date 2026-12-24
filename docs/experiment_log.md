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
*Evidence (X5):* strength 1 places 8/30 (27%) vs 25/30 (83%) at 5 (placement held 1 s); 3, 5, 7
alike (25, 25, 26 of 30). Supported at the low end; probing stays at 5. *Now (2026-12-24, held-1-s
success):* unchanged conclusion; the numbers were 20% vs 73% under the old last-state count.

**H2 (language reaches actions mostly through the imagined video).** A prompt change moves the
actions; holding the imagined video fixed (clamping) removes most of that change.
*Wrong if:* with the video clamped, a different prompt still moves the actions by about as much as
without clamping. *Current evidence:* supports H2 in open loop (X1 for an alternative goal; X6 for
the 6 primary modifiers plus neutral: clamped change 0.03 of seed spread vs 0.28–0.68 with the
modifier in the prompt, per the X6 rerun of 2026-12-24, 0.03–0.04 vs 0.3–0.75 before; X18).
**Correction (2026-12-24, audit):** this line said "all 11 modifiers"; X6 clamped only the 6
primary modifiers and the neutral "now" (48 clamped queries each), never the 4 alternate
phrasings. The conclusion stands for those 7.

**H3 (a manner modifier acts through the video, not directly on actions).** For a modifier that
works at all, its effect largely disappears when the video is clamped to the unmodified plan.
*Wrong if:* the modifier's effect on its own metric survives clamping at similar size.
*Precondition:* the modifier must have an effect to begin with. "Slowly" had none in X1, so H3 is
untested; it needs a modifier that works (lift height or approach side are the candidates).
*Update (X18, 2026-12-24):* for lift high and place left (the two with action effects), clamping
the video to the unmodified plan removes the effect entirely (H13). Open loop only; closed-loop H3
still needs a modifier with a realised effect.
**Correction (2026-12-24, audit):** "entirely" overstated it, and only one of the two is a manner
modifier. With the video clamped, the actions stay 0.019 seed spreads (median, n = 48) from the
base plan, against an unclamped modifier effect of 0.54 (lift high) and 0.84 (place left): ~97%
removed (96% and 98%). Place left rewrites the goal, so it is not a manner modifier. Lift high's
unclamped effect (0.54) is under 2× the null edit "{base} now" (0.28, X12, median over all phases),
so the one manner modifier tested barely clears the null. *Now:* H3 is supported in open loop for
one weak manner modifier (lift high, ~96% removed); untested in closed loop.

**H4 (modifier-only guidance steers continuously).** Adding w·(v_{l+mod} − v_l) to the video
velocity moves the modifier's metric monotonically with w, before success collapses.
*Wrong if:* the metric is not monotone in w over the range where success stays within 10 points
of baseline, or success falls by more than 10 points before the metric moves 0.5 SD.
*Evidence (X6, open loop):* monotone for "lift high" in carry height and partly for approach side, but small per chunk.
*Now (X6 rerun, 2026-12-24):* "lift high" raises the planned lift monotonically with w (all
phases, means: +0.43, +1.01, +2.04, +3.34 cm at w = 7, 10, 15, 25), but in the carry only from
w = 15 (medians +0.96, +2.47 cm); "from the right" moves right monotonically (−0.15, −0.29, −1.02,
−1.17 cm), mostly before release; "from the left" doesn't move (≤ +0.14 cm). Small per chunk.
*Evidence (X8, closed loop):* fails. No directional effect for w ≤ 10; lift high +7.8 ± 2.1 cm over
baseline (+9.3 ± 2.9 cm over keep low) only at w = 15, where success is 4/15 (held 1 s; 3/15 under
the old last-state count). *Now (2026-12-24, recomputed features):* still fails; the numbers moved
(the head-to-head at w = 15 was +6.0 ± 2.6 cm), the conclusion didn't.
*Note:* w = 5 is the same as simply writing the modifier into the prompt (at strength 5), so w
must be sampled densely in single digits around 5 and then further out (e.g. 10–25), plus negative
w (which should push the opposite way, the same as the opposite modifier).

**H5 (opposite modifiers are opposite).** "Lift it high" and "keep it low" (and left/right,
slowly/quickly) move their metric in opposite directions from the unmodified baseline.
*Wrong if:* both move it the same way (then the effect is "any edit to the prompt", which the
"neutral" control also measures).
*Evidence (X6):* fails for speed (both raise joint steps); fails for every pair just before release;
partly holds for lift (high raises carry height, low does nothing) and side (right goes right in carry).
*Now (X6 rerun, 2026-12-24, robot-frame side, per-strength seed spread):* speed still fails (E4 on
video + actions at w = 10: slower +0.19, faster +0.18 rad/s). Lift: in the carry, "lift high"
raises it (from w = 15) and "keep low" does nothing, as before; over all phases E4 "keep low" also
raises the planned lift (+0.43 cm at w = 10, +1.46 cm at w = 25; its alternate +1.25 cm at w = 10),
less than "lift high", mostly before release, where both keep the gripper higher. So the lift pair
is not opposite either; it is "lift high" vs nothing. Side: "from
the right" goes right (−0.29 cm at w = 10, mostly before release) and "from the left" does nothing
overall (+0.05 cm; +0.30 cm left in carry, by-phase median), so the pair is not opposite-and-equal
but not same-direction either. The old pre-grasp / pre-release side readings (including "fails for
every pair just before release", as far as side goes) were noise: they were measured relative to a
base travel of only 0.9-1.3 cm (median) at those phases.
*Evidence (X8, closed loop):* fails for approach side (left minus right ≤ 0.5 cm at every w);
for lift holds only at w = 15 (see H4). Unchanged by the 2026-12-24 metric fixes.

**H6 (E5: modifiers are linearly readable, semantically, and not only at one strength).** A linear
probe on pooled activations tells a modifier prompt from the base prompt better than it tells the
neutral word "now" from the base prompt; it transfers across paraphrases and puts opposites on
opposite sides; trained at strength 5, it still works at 1 and 7.
*Wrong if:* modifier decodability is no better than the neutral floor at every block (only "the
text changed" is encoded), or paraphrase transfer is at chance, or accuracy collapses at strengths
1 and 7 (guidance-dependent). *Note:* "above chance" alone proves nothing; every block reads the text.
*Status (2026-12-24):* no result yet. S0 (job 4838721) is still running and its probe script is
being fixed before its summary is read (see S0); X9r is collecting the dataset.

**H7 (E6: DreamZero's sampler is invertible enough for flow reversal).** Inverting a chunk with
the guided velocity and regenerating reproduces its actions within the seed-to-seed spread, at
strengths 5 and 1.
*Wrong if:* the round-trip action error exceeds the seed-to-seed distance. Tested both with a
clean full-step Euler sampler (best case) and with the production sampler (UniPC + step mask).
*Result (X11, corrected 2026-12-24): refuted.* The noise is not recovered at either strength.
Video: cosine to the true noise 0.09 (strength 5) / 0.38 (strength 1), norm 0.33 / 0.19 of a
Gaussian draw. Action (8 used dims): cosine about 0, norm 0.30. The action round trip is 0.75
seed spreads median at strength 5 and 0.40 at strength 1, but strength 1 is the broken policy, so
the actions passing there is not a usable inversion. (A first reading said the action noise was
recovered with cosine 0.80; the code review found that came from the 24 padding dims, which the
model passes through: cosine 0.94 there.) The pre-registered threshold (round trip < 1 seed spread)
was too lax: a useful inversion needs well under 0.3.

**H8 (B1: behavioural variance comes mostly through the video noise).** At a fixed state, changing
only the video noise moves the actions about as much as changing both; changing only the action
noise moves them much less.
*Wrong if:* action-noise-only changes are comparable to video-noise-only changes. *Why it
matters:* DSRL-style ("Steering your diffusion policy with latent space reinforcement learning",
Wagenmaker et al., arXiv 2506.15799) and FRS-style ("Improving robotic generalist policies via flow
reversal steering", Tang, Chen, Wagenmaker, Finn, Levine, arXiv 2606.13675) steering of the action
noise alone would then be weak for DreamZero.
*Prior evidence ("LoRN: Low-Rank Noise Steering for Generative Robot Policies", Liu, Anwar, Zhao,
Pouya, Chang, arXiv 2611.23628; on DreamZero-14B in RoboLab):* supported. Resampling video noise
changes actions several times more than resampling action noise, and video-noise RL steering beats
DSRL on action noise (+26 vs +7 points, across 10 model-task pairs; corrected 2026-12-24 from
"across WAMs"). B1 here is a replication with behaviour features.
*Result (X11, 2026-12-24): supported.* Changing only the video noise moves the actions 1.15 seed
spreads (median 1.04, i.e. as much as a fresh draw of both); changing only the action noise moves
them 0.23 (median 0.20). Replicates LoRN with behaviour features.

**H9 (DreamZero's actions read the imagined future, mostly before contact).** Swapping the
imagined video for another rollout's (actions denoised against a clamped donor video) moves the
actions towards the donor's. The effect is largest in approach and smallest in carry and release.
*Wrong if:* a donor swap moves actions no more than the seed spread (DreamZero would then be "Fast-WAM-like": the
present-state representation, not the imagined future, drives actions), or the effect is flat
across phases. *Prior work:* yes for Cosmos 3, mostly via future-token K/V ("How do world action
models use their imagined futures? Evidence from mechanistic interventions", NeurIPS 2026
submission; authors and arXiv id [UNVERIFIED]: read from the listing abstracts only, see
docs/literature.md [N4]); barely for Fast-WAM's architecture ("Fast-WAM: Do World Action Models
Need Test-time Future Imagination?", Yuan, Dong, Liu, Zhao, arXiv 2603.16666). ProWAM predicts the
phase pattern ("Learning to Use Imagination: Progress-Conditioned Future Utilization for World
Action Models", Zhu, Yu et al., arXiv 2609.06578). Test: X18.
*Result (X18, 2026-12-24): first half strongly supported, phase pattern refuted.* With the donor's
video clamped in, the actions land 0.05-0.11 seed spreads from the donor's (medians by phase,
n = 12 each; the earlier "0.05-0.17" mixed in a mean) and about 1 from their own (projection onto the
donor direction: means 0.94-1.00, medians 0.98-1.00, in every phase). The dependence is total in
every phase, including carry and release, not mostly before contact.

**H10 (readable is not writable, and writing works mid-depth).** For behaviour labels (lift height,
approach side, placed), linear decodability rises with depth, but adding the decoded direction
changes behaviour only at intermediate blocks (around 15–25 of 40). Late-block writes either do
nothing or break the rollout. *Wrong if:* write effectiveness tracks probe accuracy (best where
readability is best), or no block's write moves behaviour beyond seed spread at a success cost
under 10 points. *Prior work:* REINS on video DiTs ("Pulling The REINS: Training-Free Safety
Alignment of Video Diffusion Models via Representation Steering", Kundu, Dutta, Bose, Balachandran,
Roy-Chowdhury, arXiv 2606.17257); physics CAVs on VideoMAE ("Causal Physics Steering in Video World
Models via Concept Activation Vectors", Alam, arXiv 2605.24322). Test: S0 (stage 0) and X9r for
readability, X13 for writing. *Status (2026-12-24):* untested; S0 is still running and its probe
script is being fixed (see S0).

**H11 (naming the grasp moves the grasp).** Grasp-pose wording (from the side / top, from its
left / right side, which faces the fingers close on) moves the realised grasp pose more than
approach-side wording moved the approach path. *Why:* the arm always ends in a near-vertical
grasp (4-12 deg), which locks the final approach, so "approach from the left" has little room.
*Wrong if:* paired effects on grasp_tilt_deg, grasp_from_left, grasp_fingers_along_x are within the
neutral control's. Test: X10.
*Result (X10s, open loop, 2026-12-24): not supported at strength 5.* The grasp wordings move the
planned actions no more than a null edit (0.2-0.7 seed spreads between opposite wordings, vs 0.3-0.8
for "please"), so X10 was not run closed loop.

**H12 (modifiers on the placement stage act as weakly as on the pick).** "Bringing it to the bowl
from the left / right" shifts which side the object arrives from (place_approach_from_left) in
opposite directions, but by no more than the pick-stage side modifiers did (< 1 cm), while the
where-edits that change the goal ("put it to the left of the bowl") move the final position a lot.
*Wrong if:* the placement-approach pair separates by more than the seed spread. Test: X10 (manner)
vs X9r place_left / place_right (goal).
*Result (2026-12-24): supported.* Manner (X10s, open loop): "bringing it to the {target} from the
left / right" is 0.32 seed spreads apart at approach vs 0.31 for the null edit. Goal (X9r, closed
loop, 48 episodes each): "to the left of" ends with the object > 5 cm to the robot's left of the
receptacle in 35/48 episodes (right: 6/48); "to the right of" 34/48 right (left: 6/48); the base
prompt 3/48 left, 5/48 right. Where-edits are followed; how-edits are not.

**H13 (a modifier's effect travels through the imagined video).** (a) Sufficient: denoising the
actions under the *base* prompt against the video imagined under the *modifier* prompt reproduces
most of the modifier's action change. (b) Necessary: with the modifier in the prompt but the video
held to the base prompt's, the change disappears (X6 already found 0.03-0.04 of seed spread
survives clamping, so (b) is expected). *Wrong if:* (a) the swap reproduces < 30% of the modifier's
action change while (b) holds: then neither path alone carries it. Test: X18 swapM / clampP.
*Result (X18, 2026-12-24): supported, (a) and (b) both near-total.* Base prompt with the
modifier's video gives the modifier's actions (projection, mean over 48 units: 0.998 for lift high,
0.994 for place left; median 0.02 seed spreads from M). Modifier prompt with the base video gives the
base actions (projection means 0.003-0.008; median 0.02 seed spreads from P), the same size as X6's
clamp result. Within a chunk, given the state, the prompt reaches the actions only through the video.
*Caveat (2026-12-24, audit):* two modifiers, open loop; place left is a goal edit, and lift high's
own effect (median 0.54 seed spreads) is under 2× the null edit (0.28, X12), so "~97% removed"
(see H3) is a fraction of a small effect.

**H14 (video noise has more style headroom than modifiers).** At a fixed state, planned carry
height varies across video-noise draws with an SD near the X6 seed SD (~0.8 cm; the X6 rerun of
2026-12-24 gives 1.09 cm RMS at carry states), so best-of-8 selection shifts it by ~1.4 SD
(~+1.1 cm), as much as E4 "lift high" at w = 15 (+1.0 cm; rerun: +0.96 cm, carry median) while
staying on the model's own distribution. *Wrong if:* the within-state SD at carry states is
< 0.5 cm (or the lateral SD < 0.3 cm). Test: S-B1 (CPU, X11 records). Proposed by the
research-scientist agent, 2026-12-24.

**H15 (selecting video noise steers realised behaviour where guidance didn't).** Keeping the
highest- (lowest-) planned-lift of N = 4 video-noise candidates in each carry chunk moves realised
lift in opposite directions by >= 4 cm (max - min) with placement within 2/12 of baseline (X8 got
+7.8 cm over baseline only at 4/15 success, held 1 s; "keep low" never lowered the carry
significantly: −1.8 ± 2.0 cm at w = 15, n = 14). *Wrong if:* max - min < 2 cm, or
either arm loses > 3/12 placements. Control: random pick of 2 candidates (tests the
snapshot/restore machinery). Test: X14a. Related: LoRN (Liu et al., arXiv 2611.23628, see H8) steers
video noise with RL; FK steering ("A General Framework for Inference-time Scaling and Steering of
Diffusion Models", Singhal et al., arXiv 2501.06848) selects among particles. (Numbers updated
2026-12-24: this said "+6-8 cm only at 3/15 success".)

**H16 (the inversion fails at the sigma = 0 step, more than through guidance).** Starting the
inverse from the forward trajectory's latent at the last nonzero sigma, with 2 fixed-point
iterations, raises the video-noise cosine above 0.7 and brings the round trip under 0.3 seed
spreads at strength 5. *Wrong if:* cosine < 0.3. Test: X11b (only if needed).

## Metrics (as of 2026-12-24)

Defined in `src/sim_evals/features.py`, validated against videos of the three validation episodes.
- **Success** (`src/sim_evals/tasks.py`): the object is released (gripper open), inside the
  receptacle's opening (checked in the receptacle's frame at that step, so a bin pushed round is
  followed), and its bottom is at least 0.5 cm below the rim, **held for 1 s at some point**.
  `success_strict` also needs the object's centre below the rim. First success step = start of the
  first such 1 s. `success_final` = the check passes on the last state. **Until 2026-12-24 the
  reported success was `success_final`**; the policy sometimes re-grasps the object after placing
  it, so that undercounted placements (PR #1 review: 18 + 2 of 94 cells of X9r differ). Directional
  relations (RoboLab "left of the bowl") also need the object to have moved 5 cm; RoboLab scenes
  carry `geometry_provisional` until their bounding boxes are measured.
- **Lift height**: highest the object rises while carried, above its height at grasp.
- **Approach side**: deviation of the fingertip point's path from the straight line to the
  object, its robot-frame y component (+ = towards the robot's left). Until 2026-12-24 it was "left
  of the direction of travel", which flips sign when the object is behind the start (4 of 24
  random layouts). `approach_baseline_m` / `approach_travel_deg` give that line's length and
  heading; under 10 cm (`approach_baseline_short`) or along y the lateral metric means little.
  Also which side of the object the last 10 cm come from (robot-frame y).
  *What this means for the closed-loop sweeps (checked 2026-12-24 on the recomputed features):*
  scene 1's authored start-to-cube line is 8.1 cm, short in every authored-layout scene-1 cell
  (40/40 in X5, 115/115 in X8, 33/33 in X9, 1/1 in X3), so scene-1 approach-lateral numbers carry
  little information; scenes 2 and 3 are 11.3 and 12.7 cm. No baseline in X3/X5/X8/X9 points
  backward (|heading| ≤ 89.6°). In X9r (random layouts, scene 1 so far) 41 of 132 cells are short
  and 32 (layouts 6 and 7) point just past sideways (|heading| 90.1-94.5°), which the robot-frame
  metric no longer flips.
- **Placement side**: where the object enters the 10 cm zone around the receptacle (first 5
  steps of its first entry). Until 2026-12-24 it averaged from entry to release, so hovering and
  lowering dominated, and a re-entry could pick wrong samples.
- **Speed**: mean commanded joint step per control tick. The arm tracks commanded joint positions,
  so the model can only change speed by spacing its waypoints differently; this measures exactly
  that. `*_active_mean` versions stop at the carry release, so idle time after an early finish
  doesn't make an episode look slower.

## Runs

### X10s: open-loop gate for X10 (2026-12-24) — done (job 4855999, analysis 4960796): no pair passes
- **What ran:** `sweeps/x10s_grasp_screen.toml`, open loop at the X6 states (4 phases of the 3
  validation episodes, 2 seeds = 24 units), base prompt plus the 8 X10 wordings and a null edit
  ("{base} please"); shift of the planned action chunk in seed spreads. 15.7 min on 2 GPUs (~0.5
  GPU-h). First GPU run of the new server code: STARTUP CHECK MATCH (actions hash 6792cf052dff).
- **Result** (`$RUNS/x10s-grasp-screen/summary.md`, means over 6 units per phase; medians lower):

  | phase | null edit | side/top | left/right side | front-back/left-right faces | bin from left/right |
  |---|---|---|---|---|---|
  | approach | 0.31 | 0.30 | 0.19 | 0.43 | 0.32 |
  | pre-grasp | 0.79 | 0.32 | 0.40 | 0.68 | 0.81 |

  (Pair columns are the distance between the two opposite wordings.)
- **Gate verdict:** no pair is >= 0.75 seed spreads apart *and* >= 2x the null edit's shift at
  approach or pre-grasp. Closest: the placement pair at pre-grasp, 0.81 against a bar of 1.58 (its
  median is 0.21). Each wording moves the plan about as much as adding "please" does.
- **Decision (2026-12-24, per the gate agreed earlier):** X10 cancelled (job 4848163 and its archive
  job 4848164), saving ~24 GPU-h. H11 and the manner half of H12 are answered open loop (below).
- **Caveat:** 6 units per phase and strength 5 only; X9r strengths (below) hints that modifiers bite
  more at strength 7, which this screen did not test.

### X10: grasp-pose modifiers (2026-12-24) — cancelled: no wording passed X10s (job 4848163)
- **Correction (2026-12-24, audit):** this entry said "queued (job 4847363)" with 240 episodes.
  Current state: trimmed to 120 episodes (see GPU budget; `sweeps/x10_grasp_pose.toml`: 10 prompts
  × 3 scenes × layouts 1-4 × seed 0, ~24 GPU-h), resubmitted as job 4848163 and held until the
  open-loop gate X10s (job 4855999) picks which wording pairs to run (see Plan). The design line
  below is the original one.
- **Why:** approach-side wording barely moved behaviour (X6, X8). Observed in the videos (and
  confirmed by the new grasp metrics on validation episodes): the arm always ends in a near-
  vertical grasp (4-12 deg tilt) with the fingers closing along the robot's left-right axis, which
  locks the final approach. So name the grasp itself.
- **Prompts:** grasping it from the side / from the top; from its left / right side (+ paraphrases
  "picking it up by the left / right face"); gripping it by its front-and-back / left-and-right faces.
- **Metrics (new, features.py):** `grasp_tilt_deg`, `grasp_from_left`, `grasp_from_front`,
  `grasp_fingers_along_x` (1 = front/back faces), `grasp_finger_vs_object_yaw_rad`.
- **Design:** randomised layouts 1-4, 2 seeds, none + neutral at every (scene, layout, seed):
  240 episodes, ~48 GPU-h.
- **Hypothesis H11:** grasp-pose wording moves the grasp pose more than approach-side wording
  moved the approach path. *Wrong if:* paired effects on grasp_tilt_deg / grasp_from_left /
  grasp_fingers_along_x are within the neutral control's.

### Randomised layouts (2026-12-24)
- `tasks.sample_layout(scene, k)`: layout 0 = authored; k >= 1 = random source and receptacle
  positions in the reachable, visible box (x 0.33-0.58 m, y +-0.25 m), random source yaw, receptacle
  yaw (mug any, bin +-0.5 rad, bowl n/a), minimum separation per scene. Odd layouts put the source
  LEFT of the receptacle, even ones right (the authored scenes all have it on the right).
- Applied by a reset event (droid_environment.reset_scene_with_layout); the success check rotates
  into the receptacle's frame. meta.json records the layout; features add start positions and
  `source_left_of_target`. Sweeps take `layouts = N` or a list; cells pair on (scene, layout, seed)
  and a sweep with layouts must contain the baseline condition.
- **Checked:** preview job 4845063 rendered layouts 0-16 per scene: all objects settled where
  placed (moved < 0.1 mm, no tilt), all visible in at least one exterior camera (scene 2: the arm
  hides objects near its base from camera 1 in some layouts, as in the authored scene).
- **Metric comparability:** lift is relative to the object's height at grasp; approach deviation is
  relative to the straight line to the object; placement offset is relative to the receptacle; all
  comparisons are paired within (scene, layout, seed), so absolute-position metrics are fine too.

### X9 (fixed layout) — stopped at 33/480 (2026-12-24)
- Cancelled in favour of X9r (same prompts on randomised layouts). The 33 finished episodes are kept
  (corrected 2026-12-24 from "32"): all scene 1, 5 prompts (faster, from left/right and their
  alternates). Placed (held 1 s) 32/33; 26/33 under the old last-state count.

### X9r: E5a stage 1 on randomised layouts (2026-12-24) — done (jobs 4846378, 4856003; features recomputed 4960797-98)
- **Result, prompts (768 episodes, all finished; held-1-s success; paired with the same scene,
  layout and seed under the base prompt; mean ± SE over 48 pairs):**
  - Placed: base 33/48; neutral rewordings 35 and 40/48; the manner modifiers 29-39/48 (lift high
    29, keep low 30); the goal edits place left / right 6/48 each (success checks the original
    goal, so this is expected, see H12).
  - Manner modifiers do nothing measurable at strength 5: peak object lift changes by -1.1 to
    +1.7 cm (SE ~1.2 cm), lift high minus keep low -1.3 ± 1.4 cm (n = 43); active EE speed by
    <= 0.005 m/s for faster and slower alike; approach side by <= 2 mm. Consistent with X6 and X10s.
  - Goal edits are followed (H12): see the H12 result for the counts.
- **Result, strengths (42 episodes, strength 7, layouts 1-2, seed 0; strength-1 arm dropped):**
  placed none 5/6 at 7 (3/6 at 5), lift high 4/6, keep low 2/6, neutral 4/6, place left/right 0/6.
  Lift high vs none (both at 7): +4.8 ± 2.0 cm peak object lift, 5/5 pairs positive; keep low vs
  none: -5.3 ± 3.4 cm, 4/5 negative; lift high minus keep low +9.3 ± 4.5 cm (n = 4 with both
  grasped). The same 6 placements at strength 5: -3.5 ± 7.4 cm. **Suggestive only (n = 4-5):**
  manner modifiers may need stronger text guidance to act, in line with X8 (E4 at w = 15: lift high
  minus keep low +9.3 ± 2.9 cm). Cheapest test, not yet run: lift high / keep low / none at
  strength 7 on layouts 3-8, seed 0 (54 episodes, ~11 GPU-h).
- 16 prompts × 3 scenes × 8 layouts × 2 seeds = 768 episodes at strength 5. Activations every 3rd
  chunk.
- **Correction (2026-12-24, audit):** the strength-transfer part is no longer "6 prompts at 1 and 7
  on layouts 1-4, 156 episodes": it is strength 7 only (6 prompts + none at 5) on layouts 1-2,
  seed 0, 42 episodes (~8 GPU-h), job 4856003 (`sweeps/x9r_e5_strengths.toml`; see GPU budget and
  Plan, Cut).
- **Progress (2026-12-24, recomputed features):** 134 cells finished, all scene 1 (layouts 1-8).
  2 were featurised with the pre-fix code (no `success_final`; s1-L04-keep_low-w5-seed001,
  s1-L05-place_left-w5-seed000) and are left out. Of the other 132, placed (held 1 s) 99/132;
  under the old last-state count 77/132. The goal edits place left / place right are 0/4 each (that count
  checks the bowl, not the edited goal), so 99/124 without them. Too few cells per prompt (4-12)
  for per-prompt conclusions. The x9r `summary.md` generated today (133 cells) still counts the
  pre-fix cells; regenerate it once they are recomputed.

### X12: does language matter at all? (2026-12-24) — done (job 4848782, analysis 4854062)
- **Result** (`$RUNS/x12-prompt-controls/summary.md`; shift of the action chunk in seed spreads,
  median; 12 units per phase):

  | prompt | all | approach | pre-grasp | carry | pre-release |
  |---|---|---|---|---|---|
  | empty `""` | 1.45 | 0.97 | 1.45 | 2.90 | 1.43 |
  | "pick up the {target}" | 2.00 | 2.08 | 1.25 | 2.50 | 1.55 |
  | "wave at the camera" | 1.13 | 1.07 | 1.14 | 1.78 | 1.08 |
  | "{base} now" (null edit) | 0.28 | 0.30 | 0.44 | 0.24 | 0.20 |

- **Reading:** language matters at every phase: every task change moves the actions 1-3 seed
  spreads, against 0.20-0.44 for the null edit (medians by phase; largest pre-grasp, 0.44; this
  said "0.2-0.4" until 2026-12-24), and the effect is largest during carry. So small
  modifier effects before contact are not because language is ignored there. Oddly, an unrelated
  command ("wave at the camera") moves the actions *less* than a related counterfactual task: the
  model may fall back on the visible task when the instruction doesn't fit the scene, in line with
  "When vision overrides language: evaluating and mitigating counterfactual failures in VLAs"
  (Fang et al., CoRL 2026, arXiv 2602.17659).
- **Trust:** magnitudes only, open loop, fresh sessions: says the actions change, not that they do
  the right thing. How upstream treats the empty prompt is unchecked (it may substitute a default
  instruction), so the "" row is provisional. The summary file is mis-titled "X18 imagined-future
  donor swap" (it is X12; rows shift_pr0-3 are the four prompts in the table's order).

- Open loop at the X6 states, 4 seeds: base prompt vs empty prompt, a counterfactual task ("pick
  up the bowl/mug/bin"), an unrelated command ("wave at the camera") and the neutral "{base} now".
  Shift of the action chunk in seed-spread units, by phase (scripts/analyze_swap.py).
- **Why:** sets the scale for every modifier effect. If even the empty prompt barely moves the
  actions before contact, small modifier effects there say nothing about modifiers specifically.
- **Expectation (CAG, above; ReSteer: "ReSteer: Quantifying and Refining the Steerability of
  Multitask Robot Policies", Chen, Tian, Wang, Joffe, Lin, Chen, Karamcheti, Xu, arXiv 2603.17300):**
  small shifts in approach (vision dominates), larger after grasp.

### X18: imagined-future donor swap (2026-12-24) — done (job 4848330, analysis 4854061)
- **Result** (`$RUNS/x18-donor-swap/summary.md`; 48 units; medians; projections 0 = own, 1 = donor;
  distances in seed spreads):
  - Seed donor: swapQ projection 0.99 (pooled 0.994); 0.08 from Q, 0.99 from P. By phase, the
    distance from the donor is 0.06 (approach), 0.10 (pre-grasp), 0.05 (carry), 0.11 (release)
    (medians, 12 units each; means 0.07-0.17).
  - Modifier donor (swapM): projection 1.00 (lift high) / 1.00 (place left); 0.02 from M.
  - Modifier prompt, base video (clampP): projection 0.00 / 0.00; 0.02 from P.
  - Noise control (video held at its initial noise): 0.92 seed spreads from P (0.82-1.15 by phase).
  - No clamp misses (the analysis now asserts this).
- **Reading:** given the state, DreamZero's actions within a chunk are almost a function of the
  imagined video trajectory: swap the video and you get the donor's actions in every phase; the
  prompt has almost no effect left once the video is fixed (~97% of the modifier's change removed,
  see H3; "no effect left" until 2026-12-24). Supports H13, H2 and H3 (open loop, two modifiers,
  one of them a goal edit), and the first half of H9; refutes H9's phase pattern. With the video held at noise, the actions
  are about one seed spread away: as different as another seed, not wildly off. Whether those
  actions succeed needs closed loop. When the video is clamped, the action noise moves the actions
  only about 0.1 seed spreads (less than B1's 0.23 with free video).
- **Consequence:** steering DreamZero = steering its imagined video. Interventions on the action
  stream alone (action-noise policies, action-token activation edits) should do little; edits to
  video noise, video tokens or video guidance carry the effect. X13 should target video tokens.
- **Trust:** open loop, fresh sessions, 12 states, two modifiers. The clamp replaces the video
  input at every denoising step, so the actions see the donor's video at every noise level; a
  partial swap (late steps only) would say which noise levels matter.
- **Questions:** H9 (do actions follow a swapped-in imagined video; by phase) and H13 (does a
  modifier's effect travel through the video). Open loop at the X6 states, 4 seeds, 48 units.
- **Queries per unit:** P (base, seed A) and Q (base, seed B), both recorded; swapQ (seed A, Q's video
  stream); noise (video held at pure noise at the highest-noise timestep: the Fast-WAM control);
  for lift_high and place_left: M (modifier prompt, recorded), swapM (base prompt, M's video),
  clampP (modifier prompt, P's video).
- **Mechanism:** the server's clamp record/replay swaps the DiT's video input at every denoising
  step while actions denoise; new ClampMode.noise feeds the first pass's noise and timestep.
- **Analysis:** scripts/analyze_swap.py: projections onto the donor direction (0 = own, 1 = donor).

### GPU budget (2026-12-24)
- Asked to be economical. Trimmed queued sweeps: X10 to 1 seed and no paraphrases (240 -> 120 with
  the placement pair added), X9r strengths to layouts 1-2 (156 -> 78). Cheap open-loop tests
  (X18, E6) go first in the queue; closed-loop sweeps only where realised behaviour is the point.
- Committed now: X9r prompts 768 ep (~150 GPU-h, the E5 dataset), X10 120 (~24), X9r strengths 78
  (~16), E6 + X18 (~5), RoboLab preview (<1). Free CPU work runs alongside: S0, separability.
- *Later the same day:* X9r strengths cut again to strength 7 only, 42 episodes (~8 GPU-h, job
  4856003), and X10 (job 4848163) held behind X10s (see Plan). Cost basis throughout: ~0.2 GPU-h
  per closed-loop episode (X8: ~70 GPU-h for 345).

### X11: E6 flow reversal + B1 noise split (2026-12-24) — done (job 4846854, analysis 4851310)
- **Result** (`$RUNS/e6-inversion/summary.md`; 48 units; distances in seed spreads, ~0.05 rad).
  Every cell is **mean / median** over the 48 units (relabelled 2026-12-24: the table mixed means
  and medians; the old "production round trip 0.98 / 1.73" were the *means* at 16 and 32 steps,
  not a mean / median pair):

  | | strength 5 | strength 1 |
  |---|---|---|
  | B1: vary video noise only | 1.15 / 1.04 | |
  | B1: vary action noise only | 0.23 / 0.20 | |
  | Euler-16 round trip | 1.00 / 0.75 | 0.45 / 0.40 |
  | Euler-32 round trip | 1.21 / 0.85 | 0.45 / 0.38 |
  | production round trip, 16 inversion steps | 0.98 / 0.78 | 0.51 / 0.45 |
  | production round trip, 32 inversion steps | 1.73 / 0.89 | 0.54 / 0.47 |
  | Euler-16 regenerate vs production (sampler gap) | 0.40 / 0.30 | 0.34 / 0.27 |
  | recovered noise cosine to true, video (Euler-16) | 0.09 / 0.09 | 0.38 / 0.38 |
  | recovered noise cosine to true, action (Euler-16; 8 used dims) | -0.03 / -0.02 | 0.009 / 0.005 |
  | recovered action noise norm ratio (Euler-16) | 0.31 / 0.30 | 0.30 / 0.29 |
  | recovered action noise cosine on the 24 padding dims (Euler-16) | 0.943 / 0.943 | 0.944 / 0.945 |
  | recovered video noise norm ratio (Euler-16; true 1.0) | 0.33 / 0.33 | 0.19 / 0.18 |
  | recovered video noise isotropy (Euler-16; true noise 0.942 / 0.945) | 0.69 / 0.70 | 0.48 / 0.48 |

- **Reading (corrected after the code review and the research-scientist review, 2026-12-24):**
  - H8 holds: behaviour variance is almost all video noise, about 5x the action noise. Means
    (1.15) exceed medians (1.04) partly because each unit divides by one P-P2 distance (Jensen);
    the robust number is the ratio.
  - H7 fails: neither noise is recovered at either strength (see H7). The action-noise cosine of
    0.80 in the first reading was an artifact of the 24 padding dims (fixed in analyze_inversion.py).
  - Not "just guidance": at the same step count, the video cosine is 0.09 at strength 5 and 0.38
    at strength 1, so guidance hurts, as for plain inversion under classifier-free guidance
    ("Null-text inversion for editing real images using guided diffusion models", Mokady et al.,
    CVPR 2023, arXiv 2211.09794). But more steps *help* the noise recovery (Euler 16 -> 32 steps,
    means: cosine 0.09 -> 0.28 at strength 5, 0.38 -> 0.60 at strength 1; norm 0.33 -> 0.40).
    Only the action round trip doesn't improve. Likely cause (H16): the first inverse step evaluates the model at sigma = 0 on clean
    latents, where the noise is unidentifiable. With 16 steps at shift 5 the last nonzero sigma is
    0.25 (0.14 at 32), so that step throws away most of the noise.
  - The step mask is ruled out: inverting production latents gives the same cosine as inverting
    Euler latents (0.095 vs 0.089, means). The Euler-production sampler gap (means 0.34-0.40,
    medians 0.27-0.30) sets a floor only for the production round trip.
  - The recovered video noise is atypical (norm a third of a Gaussian draw, isotropy 0.69 vs 0.94),
    which StressDream-style typicality checks flag ("StressDream: Steering Video World Models for
    Robust Policy Evaluation and Improvement", Seo et al., CoRL 2026, arXiv 2606.00267).
- **Consequence for the plan:** FRS-style steering by inverting DreamZero's chunks ("Improving
  robotic generalist policies via flow reversal steering", Tang, Chen, Wagenmaker, Finn, Levine,
  arXiv 2606.13675) is not viable at strength 5 without a better inversion (e.g. null-text-style
  optimisation or inverting with the unguided velocity); DSRL-style noise policies ("Steering your
  diffusion policy with latent space reinforcement learning", Wagenmaker et al., arXiv
  2506.15799) should act on the video noise, not the action noise, as LoRN found. Deprioritise inversion-based steering; keep video-noise steering.
- **Trust:** 48 units at the X6 states, 2 strengths, one checkpoint. The regression check passed
  bit-exact; Euler regenerate is 0.34-0.40 seed spreads from production (means; medians
  0.27-0.30), so the Euler arm is a slightly different sampler, not a copy. Not shown: whether a better inversion would work.
  Every query is a fresh session (chunk index 0, no KV history), so this is "first chunk at a
  mid-episode image"; 12 states (3 episodes x 4 phases), the 4 seeds are not independent states.
  `euler{n}_video_roundtrip` was never computed (P2 exports no final video); fix the plan if needed.
- **Questions:** H7 and H8. What runs: `sweeps/e6_inversion.toml` (`scripts/invert_chunks.py`),
  job 4838710 failed (stored video latents were in the scheduler's (B,F,C,H,W) layout, injection expects (B,C,F,H,W); fixed in the server), rerun as 4846854. The regression check 4838704 passed (5/5 bit-exact). Production and 16-step Euler sampling both ran on GPU (9 and 17 passes). 48 (state, seed)
  units at the X6 states; strengths 5 and 1; Euler with 16 and 32 steps; production regenerate;
  B1 with 3 video-only and 3 action-only noise draws. Analysis: `scripts/analyze_inversion.py`.
- **Method notes (from FRS and DSRL):** FRS uses plain Euler reversal (10 steps on pi0.5) and
  finds in-distribution actions map to smaller-norm noise; we log the recovered noise's norm and
  its cosine to the true noise. DSRL warns a concentrated action distribution limits noise
  steering; B1 measures how much the action noise matters at all.
- **New server controls** (sampler, n_steps, store/inject latents): written 2026-12-24, untested
  on GPU until this run. The regression check covers the old controls.

### S0: E5a stage 0, block map from existing records (2026-12-24) — still running (job 4838721); no result yet
- **Status (2026-12-24, audit):** still running; no result has been read. The probe script is being
  fixed before its summary is used: (1) guidance-strength accuracy is meaningless on the pooled E1 +
  X8 data, where always guessing strength 5 scores 0.81 (375 of 465 episodes are at strength 5), so
  strength will be scored by balanced accuracy on E1 only; (2) a `placed` probe must beat a
  condition-lookup baseline (AUC 0.69 per the audit, not re-derived here), not 0.5. Also,
  `placed` is read from features.json `success`, which was the last-state count when S0 started;
  the rerun should use the recomputed (held-1-s) features.
- **Question:** which blocks, denoising steps and token types carry upcoming behaviour (planned
  height change, travel, joint step, gripper, episode outcome) and guidance strength?
- **What runs:** `scripts/probe_blocks.py` on E1 + X8 records (every 3rd chunk, ~9,000 chunks,
  random projection 5120 → 256), job 4838721 (CPU). Ridge probes, grouped CV by (scene, seed),
  leave-one-scene-out at the best site. Tested on synthetic data with a planted signal (found).

### X9: E5a stage 1, prompt contrast closed loop (2026-12-24) — stopped (33/480 done), replaced by X9r
- **Correction (2026-12-24, audit):** this said "queued" and "~85 GPU-h". It was stopped after 33
  cells (see "X9 (fixed layout)" above) and replaced by X9r; the strengths part by X9r strengths.
  At ~0.2 GPU-h per episode the 675 episodes below would have cost ~135 GPU-h, not 85.
- **Question:** H6. What runs: `sweeps/x9_e5_prompts.toml` (16 prompts at strength 5 × 3 scenes × 10
  seeds = 480 episodes; job 4838839) and `sweeps/x9_e5_strengths.toml` (6 prompts at strengths 1 and
  7, plus none at 5, × 5 seeds = 195; job 4838844). Activations on every 3rd chunk. ~85 GPU-h.
- **Prompt set:** two nulls ("now", "please"); lift high/keep low and left/right each with a
  paraphrase; slowly/quickly; gently; and two where-edits that rewrite the goal ("put the cube to
  the left/right of the bowl"), metric `place_offset_y_m` (final object offset, + = robot's left).

### X8: E4 closed loop (2026-12-23) — done (stage 1: seeds 0–4); stage 2 not worth running as is; features recomputed 2026-12-24
- **Question (H4, H5):** in closed loop, does modifier-only guidance on the imagined video move
  each modifier's own behaviour metric in its own direction, growing with w, before success
  collapses?
- **What ran:** `sweeps/x8_e4_closed_loop.toml`, job 4706345 (8 tasks × 2 RTX, 4.5 h, ~70 GPU-h).
  3 scenes × 5 seeds × 23 conditions = 345 full episodes, paired by (scene, seed) with this run's
  own baseline. Features recomputed after the lift fix below (jobs 4796834, 4796854).
- **Metric bug found and fixed while reading this (also affects E1):** lift and approach were
  measured from the *first* gripper close. Missed grasps are common (baseline: 2.7 closes per
  episode), so after a miss the lift read 0 cm even in placed episodes. Now the carry is the
  gripper-closed interval in which the object rises most (`features.carry_phase`), and
  `grasp_attempts` is reported. Baseline lift went from 9.6 to 14.6 cm; every episode lifted.
- **Results (recomputed 2026-12-24 from the fixed features; Δ = paired difference from baseline,
  mean ± s.e. over (scene, seed) pairs, 15 pairs per cell unless marked; placed = held 1 s, with
  the old last-state count in parentheses where it differs):**

  | condition | w=3 | w=5 | w=7 | w=10 | w=15 |
  |---|---|---|---|---|---|
  | placed, baseline 13/15 (12) | | | | | |
  | lift high | 14 | 15 (14) | 10 | 9 | **4** (3) |
  | keep low | 13 (11) | 11 (10) | 10 (9) | **3** | **1** (0) |
  | from left | 13 (12) | 14 (13) | 14 (12) | 14 (12) | 13 (11) |
  | from right | 12 (11) | 13 (11) | 13 (9) | 15 (13) | 12 (7) |
  | neutral "now" | | 15 (13) | | | 13 |
  | Δ lift (cm) | | | | | |
  | lift high | +1.7±0.5 | +2.5±0.8 | +2.0±0.5 | +2.9±1.0 | **+7.8±2.1** (n=14) |
  | keep low | +1.0±0.5 | +1.7±0.5 | +3.1±1.4 | +1.2±2.1 | −1.8±2.0 (n=14) |
  | from left | +1.4±0.6 | +1.3±0.7 | +1.4±0.5 | +0.4±1.0 | +1.8±0.7 |
  | from right | +1.7±0.5 | +0.4±1.1 | −0.1±0.8 | +1.5±0.4 | +1.4±1.5 |
  | neutral | | +1.4±0.6 | | | −0.1±1.6 |
  | lift high − keep low (same seed, w) | +0.7±0.8 | +0.9±0.8 | −1.1±1.3 | +1.6±1.8 | **+9.3±2.9** (n=13) |

  **Correction (2026-12-24, audit):** the keep-low Δ lift at w = 10 and 15 read +2.2 ± 1.9 and
  +1.1 ± 1.6 cm (stale, from an earlier feature version); current values are above. Missing pairs
  at w = 15 are episodes with no carry (lift undefined). Success counts were the last-state
  count until 2026-12-24 (see Metrics); lift values are unchanged by that fix.

  - **Lift:** most E4 conditions, neutral included, raise the lift a little (generic): median paired
    Δ over all 22 E4 conditions +1.2 cm (mean +1.6 cm, 328 pairs); per-condition means mostly
    +1.0 to +3.1 cm. Exceptions (mean Δ < +0.5 cm): from left w = 10 (+0.4), from right w = 5
    (+0.4) and w = 7 (−0.1), keep low w = 15 (−1.8), neutral w = 15 (−0.1); and lift high w = 15
    (+7.8) is far above. **Correction (2026-12-24, audit):** this said "every E4 condition,
    neutral included, raises the lift by about 1.5 cm", which overstated it. Head to head, "lift
    high" minus "keep low": +0.7, +0.9, −1.1, +1.6 cm for w = 3–10 (pooled +0.5 ± 0.6 cm, 60 pairs),
    and **+9.3 ± 2.9 cm only at w = 15** (n = 13), where success has fallen to 4/15 and 1/15.
    (Before 2026-12-24: +1.2 at w = 10, pooled +0.4 ± 0.6, and +6.0 ± 2.6 at w = 15, from the
    stale keep-low values.) "Keep low" never lowers the carry significantly (−1.8 ± 2.0 cm at
    w = 15, the only negative mean).
  - **Approach side: null.** "From the left" minus "from the right", pooled over all w (75 pairs,
    mean ± s.e.): lateral deviation +0.1 ± 0.1 cm, final-approach side +0.2 ± 0.1 cm (robot-frame
    y, + = left; before the 2026-12-24 metric fix: +0.0 ± 0.1 and +0.1 ± 0.1 cm). Scene 1's
    start-to-cube line is 8.1 cm (`approach_baseline_short` in all 115 scene-1 cells), so its
    lateral numbers mean little; scenes 2-3 alone (50 pairs) give the same, +0.1 ± 0.1 and
    +0.2 ± 0.1 cm. The largest single-w difference is final side +0.5 ± 0.2 cm at w = 15. Against
    baseline, every side condition and neutral stays within −0.1 to +0.2 cm (lateral).
  - **Success:** "keep low" collapses first (3/15 at w = 10, 1/15 at 15; mean 5.1 and 5.0 grasp
    attempts per episode, median 3, vs baseline mean 2.7, median 2); "lift high" falls to 4/15 at
    15; the side modifiers keep 12-15/15 at every w (with the old last-state count, "from right"
    seemed to drop to 7/15 at w = 15: all 5 extra episodes held a placement for 1 s and ended
    with the gripper closed again, i.e. re-grasped after placing); **neutral at w = 15 keeps
    13/15.** Caveat: "now" is close to the base prompt, so its third-branch push could be smaller
    and the collapse a matter of push size, not meaning. **Checked 2026-12-24** (was "not yet
    checked"): the logged ratio |v_{l+mod} − v_l| / |v_l − v_neg| in the X6 records (open loop,
    48 queries per (modifier, w), means) is 0.37 for neutral (0.365-0.377 across w) and 0.45-0.48
    for keep low; the applied push is (w/s)·ratio with s = 5. Neutral at w = 15 pushes
    3 × 0.37 ≈ 1.1, more than keep low at w = 10 (2 × 0.47 ≈ 0.95), yet keeps 13/15 against 3/15.
    So push size alone doesn't explain the collapse; what the modifier says matters. (The X8
    episodes' own ratios were not saved in meta.json; this uses the X6 open-loop values.)
- **Reading:**
  - H4 **fails** for these modifiers by its own criterion. Within the working range (w ≤ 10) no
    modifier moves its metric in its own direction beyond the generic E4 effect. The only
    directional effect (lift high: +7.8 cm over baseline, +9.3 cm over keep low) appears at
    w = 15, after success has fallen by 60 points (13/15 → 4/15). Unchanged by the 2026-12-24
    fixes, except that the side modifiers now stay within one placement of baseline at every w.
  - H5 **fails** for approach side in closed loop; for lift it holds only at w = 15.
  - Consistent with X6: manner modifiers barely move a single planned chunk; closed loop did not
    compound them. Language acts through the video (X6 clamping), but these manner phrases don't
    change the imagined video in a way the actions follow.
- **Trust:** paired within one run, 15 pairs per cell, metrics checked by hand on episodes
  (lift values now match the videos' carries). Weak points: 5 seeds; render noise; the
  "lifted" filter is trivially met now (7 of 345 episodes lift < 1 cm, 2 have no carry).
- **What next (decision for the user):** more seeds won't rescue a pooled +0.1 ± 0.1 cm. Options:
  (a) modifiers about *where* rather than *how* (goal location, e.g. "on the left side of the
  bowl", or which object), which the imagined video must depict and X1's alternative-goal
  prompt moved strongly; (b) E4 on video + actions (X6: much larger per-chunk effects, but for
  speed they were not directional); (c) E3 clamp test (H3) on lift high at w = 15, the only
  directional effect we have, accepting the low success.

### X5: E1 closed loop, guidance strength (2026-12-23) — done
- **Question (H1):** does guidance strength change closed-loop behaviour?
- **What ran:** `sweeps/e1_strength.toml`, job 4564429. 3 scenes × 10 seeds × strengths 1, 3, 5,
  7, no modifier, full 30 s episodes (120). Paired by (scene, seed); renders differ (X4r).
- **Result (recomputed 2026-12-24: placed = held 1 s; 95% Wilson CI; failure labels from the
  current features; the failure columns overlap only at strength 1, where the 3 never-lifted
  episodes also count once as closed and twice as released; time to success = mean over the placed
  episodes, n = placed):**

  | strength | placed (95% CI) | old last-state count | failed: lift < 1 cm | failed: released, not placed | failed: gripper closed at 30 s | mean time to success |
  |---|---|---|---|---|---|---|
  | 1 | 8/30 = 27% (14–44%) | 6/30 | 3 | 9 | 13 | 23.7 s |
  | 3 | 25/30 = 83% (66–93%) | 23/30 | 0 | 2 | 3 | 18.8 s |
  | 5 (default) | 25/30 = 83% (66–93%) | 22/30 | 0 | 0 | 5 | 18.2 s |
  | 7 | 26/30 = 87% (70–95%) | 26/30 | 0 | 2 | 2 | 16.9 s |

  By scene, placed at 1/3/5/7: scene 1 3/9/10/10, scene 2 2/6/6/6, scene 3 3/10/9/10 (old
  last-state: scene 1 2/7/8/10, scene 2 1/6/5/6, scene 3 3/10/9/10).
  **Correction (2026-12-24, audit):** the earlier table said strength 1 had 13 "never lifted" and
  11/5/6/2 "released, missed". With the current features only 3/30 strength-1 episodes lift the
  object < 1 cm; released-and-unplaced is 9/2/0/2. Strength-1 failures are mostly carries that never
  end in a placement (13 of 22 end with the gripper closed, 5 of them over the receptacle's
  opening; all 8 scene-2 failures carried the can ~10-14 cm high and never released). The 5
  strength-5 failures all end with the object still held, 2-10 cm (xy) from the receptacle's
  centre, 3 of them over its opening.
- **Reading:** H1 supported at the low end. Strength 1 breaks the task (it lifts the object in 27
  of 30 episodes but rarely completes a placement, and moves more slowly when active: end-effector
  speed −1.1 ± 0.2 cm/s against strength 5, d = −1.28, 30 pairs), so it is not "the same
  behaviour, cheaper": probing can't run at strength 1. Strengths 3, 5 and 7 are indistinguishable
  on success with 30 episodes; 7 is slightly faster (−1.3 ± 0.6 s, d = −0.47, 22 pairs placed at
  both) and its paths are slightly more direct (lateral deviation −0.3 ± 0.1 cm, d = −0.55; scenes
  2-3 only, where the approach line is long enough: −0.45 ± 0.14 cm, d = −0.73).
  *Correction (2026-12-24):* this read "it often fails to pick the object up and often misses
  the target"; the first half was wrong (see above). Success 20/77/73/87% under the old count.
- **Lift fix (see X8):** E1 features recomputed (job 4796854); success numbers unchanged by that
  fix. The 2026-12-24 success fix did change them (above).
- **Trust:** placement rule verified on validation videos; 10 seeds per scene. Failure labels are
  from features, not yet checked on video: watch a sample of strength-1 failures (dashboard).
- **Consequence:** E3's strength-1 arm would compare a broken policy against a working one. It
  stays in the plan only as a cheap arm, interpreted with that caveat.

### X6: open-loop modifier screen (2026-12-23) — done; analysis rerun 2026-12-24
- **Question:** which modifiers move the planned actions in their own direction, under (a) the
  modifier written into the prompt at strengths 1–10, (b) E4 modifier-only guidance w = −5…25
  (video, and video + actions), (c) the modifier with the video clamped to the base plan?
- **What ran:** `sweeps/x6_modifier_screen.toml`, jobs 4561218 + 4563199 (tasks 1–2 rerun:
  their servers took >10 min to load with 8 loading at once; the client's wait is now 30 min).
  8,352 queries: 4 recorded states (approach, pre-grasp, carry, pre-release) × 3 scenes × 4 seeds.
  Analysis: `scripts/analyze_modifier_screen.py` (mean and by-phase median tables).
- **Built-in exactness:** E4 at w = 0 and base clamped to its own plan reproduced base exactly in
  384/384 queries.
- **Results (analysis rerun 2026-12-24 with the fixed `analyze_modifier_screen.py`; mean ± s.e.
  over the 48 (state, seed) units of the paired effect on the modifier's own planned metric, in
  seed spreads, with the raw value in brackets; by-phase numbers are medians over 12 units):**
  - **What changed in the analysis (2026-12-24):** the seed spread is now per strength, pooled as
    RMS over all states (one scale per metric, so phases compare); the earlier version divided
    effects at strengths ≠ 5 by the strength-5 spread. Side is now robot-frame +y (+ = left); it
    was the deviation from the base plan's direction of travel, which is noise where the base
    barely moves: base travel is 2.2 cm (approach), 1.3 cm (pre-grasp), 9.2 cm (carry) and 0.9 cm
    (pre-release), medians over 3 states. Every ratio now has its raw value next to it. The
    seed-spread ratios of the earlier version (e.g. "+5.4 / +4.9 seed spreads" for speed) are
    superseded; where a reading changed, the old one is quoted below and marked.
  - **Seed spread (base plan, strength 5, by phase):** lift 0.00 / 1.97 / 1.09 / 0.11 cm, side
    0.46 / 0.39 / 1.18 / 0.42 cm, joint step 0.070 / 0.085 / 0.113 / 0.042 rad/s (approach /
    pre-grasp / carry / pre-release).
  - **Clamping.** With the video clamped to the base plan, every clamped modifier (the 6 primary
    ones and neutral; the alternates were never clamped) moves the actions 0.03 seed spreads
    (+0.001 rad) against 0.28-0.68 with the modifier in the prompt at strength 5, and its own
    metric by ≤ 0.01 seed spreads. Language reaches the actions almost only through the imagined
    video (H2, and the mechanism behind H3). (The earlier version said 0.03–0.04 vs 0.3–0.75, "all 11
    modifiers"; same conclusion.)
  - **Size isn't meaning.** The neutral word "now" changes the actions as much as "faster" and
    "slower" (0.31 seed spreads at E4 w = 5 vs 0.28-0.31) and about half as much as "lift high"
    or "keep low" (0.57-0.67); at w = 25, 0.83 vs 0.71-1.78. Only direction on a modifier's own
    metric counts. (Earlier version: 0.36 at w = 5, 0.95 at w = 25.)
  - **Prompting (modifier written in) at any strength 1–10:** small and not directional on the
    corrected scale. Every primary manner modifier moves its own metric by at most ~0.3 seed
    spreads (raw ≤ 0.3 cm, ≤ 0.011 rad/s); "lift high" and "keep low" both raise the planned lift a
    little (+0.1 to +0.3 cm at most strengths); "from the left" and "from the right" stay within
    ±0.15 cm. Of the alternates (strength 5 only), "keep low" alt raises lift +0.55 cm
    (+0.49 ± 0.19); the others move ≤ 0.19 cm. E4 separates the modifiers better.
  - **E4 on the video, w = 10 (all phases, means):** "lift high" +0.89 ± 0.40 (+1.01 cm) and
    "keep low" alt +1.11 ± 0.30 (+1.25 cm) both *raise* the lift ("keep low" +0.38 ± 0.31,
    +0.43 cm); "from the right" moves slightly right, −0.42 ± 0.35 (−0.29 cm); "from the left"
    does nothing, +0.07 ± 0.10 (+0.05 cm). Further out, lift high +1.81 ± 0.50 (+2.04 cm) at
    w = 15 and +2.96 ± 0.70 (+3.34 cm) at 25; keep low +1.29 ± 0.55 (+1.46 cm) at 25; from right
    −1.46 ± 0.67 (−1.02 cm) at 15 and −1.67 ± 0.87 (−1.17 cm) at 25; from left ≤ +0.14 cm.
  - **Speed fails H5:** "slower" and "faster" both raise the planned joint step (E4 on video +
    actions at w = 10: +2.35 ± 0.12 (+0.192 rad/s) and +2.18 ± 0.09 (+0.178 rad/s); at w = 5
    +0.75 and +0.72, +0.06 rad/s each). Dropped from closed loop. (Earlier version: +5.4 and +4.9
    seed spreads, superseded.)
  - **By phase (E4 on video, medians, 12 units):** "lift high" raises the carry only from w = 15:
    +0.96 cm (w = 15), +2.47 cm (w = 25), −0.04 cm at w = 10; "keep low" does nothing during the
    carry (−0.08 to +0.09 cm at every w, video + actions included). "From the left" moves the
    carry left +0.30 / +0.41 / +0.43 cm at w = 10 / 15 / 25 and ≤ 0.24 cm elsewhere; "from the
    right" moves right before release (−0.42 / −0.81 / −0.77 cm at w = 10 / 15 / 25) and a little
    in approach (−0.13 to −0.24 cm), not in carry. Nothing moves side at pre-grasp (|effect|
    ≤ 0.24 cm).
  - **Before release:** for *lift*, the opposites still look alike: "lift high" and "keep low"
    both keep the gripper higher (+0.28 and +0.25 cm at w = 10; +7.8 and +6.2 cm at w = 25;
    video + actions w = 10: +1.18 and +1.32 cm), and with video + actions "faster" and "slower"
    both speed up (+0.22 rad/s each at w = 10). For
    *side*, the earlier "everything looks alike before release" was noise: the old side metric was
    relative to a base travel of 0.9 cm (pre-release) and 1.3 cm (pre-grasp) median, so the
    old pre-grasp / pre-release side readings meant nothing. On the robot-frame metric only "from
    the right" moves there (right, see above); "from the left" doesn't (−0.13 to +0.11 cm).
  - **Earlier readings that no longer hold (2026-12-24):** "'From the right' shifts the carry
    path right 0.2–0.8 cm (w = 5–25)" (now: carry −0.19 to +0.09 cm; its effect is before
    release) and "'from the left' shifts the approach left 0.1–0.4 cm" (now: approach −0.12 to
    +0.03 cm; its effect is in carry). "Lift high +1.0 cm at w = 15 and +2.5 cm at w = 25 in
    carry" holds (+0.96, +2.47); the carry lift spread is 1.09 cm (RMS), not 0.8 cm.
  - The old per-phase seed-spread units were misleading for lift before release and undefined
    during approach (spread 0): the earlier "+20 to +50" lift numbers were that artefact. The
    rerun uses one RMS scale per metric and reports cm next to every ratio.
  - **E4 diagnostic:** the logged ratio |v_{l+mod} − v_l| / |v_l − v_neg| (video) averages
    0.41-0.42 over all modifiers at every w, including w = 0 (0.408) and w = −5 (0.409): it does
    not depend on w. The applied push is (w/s)·ratio.
- **Decision:** closed-loop E4 (X8) with lift height and approach side, w = 3, 5, 7, 10, 15 on the
  video, plus the neutral control. Speed only if we later want a deliberate negative example.
- **Status:** current (analysis rerun 2026-12-24). One weakness: one planned chunk is a short
  window; closed loop is the real test. The rerun summary was produced 2026-12-24 by the fixed
  `scripts/analyze_modifier_screen.py` from the X6 records (8,352 queries, 0 dropped).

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
  **Correction (2026-12-24, audit):** the logged ratio |v_{l+mod} − v_l| / |v_l − v_neg| does not
  depend on w and is not 0 at w = 0 (X6: 0.41-0.42 over all modifiers at every w, 0.408 at w = 0;
  0.45-0.46 for lift high, 0.45-0.48 for keep low, 0.37 for neutral). What is 0 at w = 0 is the
  push actually applied, (w/s)·ratio.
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
  video direction is ~45% of the size of the text-guidance direction. The push actually applied is
  (w/s) times that, ~0.9 of the guidance term at w = 10, s = 5 (corrected 2026-12-24, PR #2 review;
  the server now also reports `e4_push_ratio`).
- **Correction (2026-12-24, PR #2 review):** this run's clamp arm with a modifier prompt (`lift_high`
  + clamp) clamped to the wrong reference. From chunk 1 the reference restored a snapshot built
  under the modifier prompt; upstream drops the history when the prompt changes, so the reference
  planned as if at a first chunk. Fixed: the reference keeps its own base-prompt chain, and the
  server flags `history_reset`. No reported result used this arm (open-loop screens are fresh
  sessions); the planned closed-loop H3 clamp test would have.

### X3: closed-loop validation on Kempner, Isaac Sim 6 (2026-12-23) — current
- **Question:** does the full loop work on the new stack, in all three scenes?
- **What ran:** `sweeps/validate.toml`, one 450-step episode per scene at strength 5. Jobs 4533670
  (scene 1), 4552105 (scene 2), 4552593 (scene 3). RTX PRO 6000, startup hash `6792cf052dff` matched.
- **Result:** all three placed the object (new rule): cube in bowl, can into mug (8 mm deep, so not
  "strict"), banana in bin. About 220 s per episode. Rechecked 2026-12-24 with the held-1-s success:
  3/3 (unchanged; last-state also 3/3).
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

Updated 2026-12-24 after E6, X18 and X12 (re-ranked with the research-scientist agent). Details
in `docs/plan_e5_e6.md`. Headline: within a chunk, DreamZero's actions follow its imagined video
almost exactly (X18), so steering means steering the video. Inversion-based steering is out (E6).

1. **Running / queued (2026-12-24, evening):** S0 refit with held-1-s `placed` labels (CPU, job
   4960883). Nothing on GPUs. X9r, X9r strengths, X10s and the RoboLab preview are done; X10
   cancelled by its gate.
2. **Free, next (CPU):** S-B1 (H14): planned-feature spread across video-noise draws at fixed
   states, from the X11 records, plus the inversion diagnostics for H16 (pooled-denominator ratios,
   recovered noise regressed on true noise and x0, the inverse's timesteps). X20 CMI by phase from
   the X6 arrays. S0's 3-PC separability (after Hong et al., "Steering robustness into world action
   models via mechanistic interpretability and optimal control", arXiv 2607.14943).
3. **After S0 / X9r:** X13 activation addition, targeting *video* tokens at early denoising steps
   (X18: actions only read the video).
4. **If S-B1 passes (best-of-8 moves planned carry height >= 1 cm):** X14a (H15), closed-loop
   video-noise selection, ~18 GPU-h, needs client support (snapshot, N candidates, score, restore).
   Replaces inversion-based steering; records activations on candidates for prompt-free X13 directions.
5. **RoboLab spike:** 2-3 episodes on each of 8 ported tasks (~5 GPU-h), once the preview passes.
   *Preview (job 4853902, 2026-12-24):* all 8 RoboLab scenes (101-108) load in Isaac Sim 6 and the
   task objects settle in place (moved < 0.04 mm, no tilt). The "ok: false" on 103, 104, 107, 108 is
   the preview's root-height check (bins and the butter have their root at or below the table top;
   their boxes sit on it), not a fall. Each scene then stopped with KeyError at layout 1: RoboLab
   scenes have no randomised-layout rule, so they run at layout 0 only. Still to do before the
   spike: fill each SceneSpec's geometry from the printed bounding boxes (clears
   `geometry_provisional`).
6. **Only if needed:** X11b (H16), inversion repair (start the inverse at the last nonzero sigma
   from the recorded trajectory, plus 2 fixed-point iterations as in "ReNoise: real image inversion
   through iterative noising", Garibi et al., arXiv 2403.14602), ~1.2 GPU-h plus a server change;
   only if the thesis needs FRS-style offline labelling.
7. **Deferred:** X15 placed-probe value function, X16 manifold steering, X17 visual-context
   steering, X19 Robometer scoring, X12b subtask sequences, X18b partial swaps (which noise levels
   of the video matter).

**Cut:** null-text optimisation (backprop through the 14B DiT; targets the smaller error term) and
further inversion variants; the E3 strength-1 arm; the strength-1 arm of X9r strengths (decided
2026-12-24: strength 1 is a broken policy; saves ~8 GPU-h; resubmitted as job 4856003, 42 episodes).
**Gated (decided 2026-12-24; resolved the same day: no pair passed, X10 cancelled):** X10 (job 4848163, ~24 GPU-h) is on hold until X10s (job 4855999,
`sweeps/x10s_grasp_screen.toml`, ~0.55 GPU-h) shows which wording pairs move the planned actions
apart by >= 0.75 seed spreads and >= 2x the null edit at approach or pre-grasp; X10 then runs only
those pairs (plus none/neutral).

**Done:** X4c, X4r, X5 (E1), X6 (screen), X8 (E4), X9r (E5 dataset), X10s (gate: X10 not run), X11 (E6/B1: H8 holds, H7 refuted), X12
(language moves actions 1-3 seed spreads, null edit 0.28, median over all phases), X18 (actions
follow the video: H13 supported, H9's phase pattern refuted), randomised layouts (checked), storage archive.

## Open issues to revisit

- **Corrections 2026-12-24 (metric fixes + independent audit).** Revised today, in place, with
  dated notes:
  - *Metric fixes (commit 868e90c; features recomputed for X3, X5, X8, X9, X9r):* success is now
    placement held 1 s (`success`), not the last state (`success_final`). Every closed-loop
    success count in this log was last-state; tables now show held-1-s counts with the old ones
    in parentheses. Changes: X3 3/3 (unchanged); X5 8/25/25/26 of 30 at strengths 1/3/5/7 (was
    6/23/22/26); X8 baseline 13/15 (12), from right w = 15 12/15 (7), keep low w = 15 1/15 (0),
    lift high w = 15 4/15 (3), and 14 other cells (18 of 23 changed, all upward); X9 32/33 (26);
    X9r 99/132 (77; 2 pre-fix cells left out). Approach lateral metrics now use robot-frame y;
    scene 1's start-to-cube line is < 10 cm in every authored-layout cell, so scene-1
    approach-lateral numbers carry little information. No conclusion changed except X5's failure
    description and X8's "from right" success at w = 15.
    Placement side now uses the first 5 steps of zone entry; active-phase speed metrics added.
  - *Audit:* X5 failure labels recomputed (strength 1 lifts; it fails to place); X8 Δ lift table
    regenerated (keep-low values were stale) with the H4/H5/H15 lines that cite it; "every E4
    condition raises lift ~1.5 cm" softened (median +1.2 cm, exceptions listed); neutral vs keep
    low push size checked (push size alone doesn't explain the collapse); the E4 ratio does not
    depend on w (X4c); X6 clamping covered 6 primary modifiers plus neutral, not 11; H3/X18
    "removes entirely" → ~97%, for one weak manner modifier; X10, X9, X9r strengths entries made
    consistent with the budget and plan; S0 marked still running with its probe-script fixes;
    X11 table labelled mean / median; X12 null edit 0.20-0.44; citations completed.
  - *X6 analysis rerun (fixed script):* per-strength seed spread, robot-frame side, raw values
    next to ratios. Speed still fails H5; "from the left/right" side readings moved phase (left:
    carry; right: before release), and the old pre-grasp / pre-release side readings were noise.

- **Pipeline changes from the PR reviews (2026-12-24).** Server: binds 127.0.0.1 unless
  `--host` is given; refuses a bad control on rank 0 before broadcasting it (a refusal inside the
  forward used to stop rank 1 for good); E4 can't follow a restore; at most 3 snapshots. The
  default path is unchanged, so the startup hash must still match. Sweeps: `.partial-*` cells are
  never counted (none held a meta.json, so no reported number changes); a STARTUP CHECK MISMATCH
  now stops the task; holygpu7c2313 is excluded.

- **From the code review (2026-12-24).** (1) Fixed 2026-12-24: replay and noise clamp modes now
  hand the DiT a copy of the stored tensor. Rerun the regression check with the next server
  deploy. X18's clampP results agree across both modifiers (0.02 seed spreads each), which argues
  against corruption before the fix. (2) analyze_swap.py labels phases by chunk order within an episode; assert 4 chunks per episode
  or carry the phase name from screen_states. (3) How upstream treats an empty prompt (X12's "")
  is unchecked.

- **Data retention (2026-12-24).** Netscratch deletes files 60 days old. All run folders are now
  archived to lab storage (`$RESULTS/runs/`, jobs/archive.sbatch; every sweep queues one when it
  ends). The per-chunk activation records in `$DZ_LOGS` are NOT archived (too big): E1/X8 records
  expire in late February 2027, so E5 probe datasets should be extracted (and thereby archived)
  before then.

- **Which way is "left"?** The approach metric used left of the direction of travel until
  2026-12-24; it now uses robot-frame y (+ = the robot's left), as does X6's planned side since its
  rerun. The model's idea of "left" may follow a camera. The sign test (left vs right move it
  oppositely) doesn't depend on the convention, but interpreting the direction does.
- **Plausibility at large w.** Large E4 weights may produce implausible imagined video. Track the
  E4 ratio |v_{l+mod} − v_l| / |v_l − v_neg| logged per step, and decode some imagined frames.
- **Strength 1 and success.** Confirmed by X5: strength 1 places 8/30 = 27% (held 1 s; 20% under
  the old last-state count). Corrected 2026-12-24: it does lift the object (27/30); it fails to
  complete placements (9 released off target, 13 still gripping at 30 s). E3's strength-1 arm
  compares against a broken policy; interpret with care or drop (cut, see Plan).
