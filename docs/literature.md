# Literature synthesis

Per-paper notes for the thesis "Probing and steering world-action models". Each entry has: what the paper does, the parts that matter here, the numbers worth remembering, and what it suggests for DreamZero-DROID. Experiments that come out of these notes are collected at the end, and the ones worth running now are in `docs/plan_e5_e6.md` (section "Ideas from the literature").

Read from the arXiv PDFs on 2026-12-24 (main text, with results and ablations) unless marked otherwise. Bracketed numbers are labels for this file, following the order of the `thesis.txt` bibliography. [N#] marks papers that are not in that bibliography.

---

## The model under study

### [6] DreamZero: World Action Models are Zero-shot Policies (Ye et al., NVIDIA, arXiv 2602.15922)

**What it is.** A 14B world-action model (WAM) built on Wan2.1-I2V-14B. It jointly denoises a video chunk and an action chunk with flow matching, conditioned on language, proprioception and the observation history. It frames the joint model as video prediction times an inverse-dynamics model (IDM), p(o, a | history, c, q) = p(o | history, c, q) · p(a | o, q), but trains one network end-to-end, not two. Autoregressive over chunks with teacher forcing: training attends to clean earlier chunks; at inference, real observations replace the predicted frames in the KV cache after each chunk, so video errors do not compound. Video and action share one denoising timestep during training.

**Facts that matter for our harness.**
- DROID training samples video at 5 FPS and actions at 15 Hz. One chunk covers 1.6 s. Its visual memory is about 6 s.
- **Most failures are video failures.** "The policy faithfully executes whatever trajectory the video predicts", on both AgiBot and DROID. This is the paper's own evidence for treating video as the plan. It is why E4 steers the video branch, and why B1 (the video-noise vs action-noise split of behaviour) matters.
- CFG parallelism across 2 GPUs (cond and uncond). DiT caching reuses a velocity when the cosine similarity between successive velocities passes a threshold, cutting 16 steps to about 4 effective. Our runs use the fixed `dit_step_mask` instead, which is the same idea on a fixed schedule.
- **DreamZero-Flash** decouples the noise schedules: video timesteps are biased towards high noise (Beta(7,1)), so the model learns to output clean actions from noisy video. This makes clear that, in the base model, actions are read off a video that is denoised at the same rate. Our E6 inversion runs on the coupled schedule.
- Ablations: 14B beats 5B (50% vs 21% on PnP Easy); autoregressive beats bidirectional (smoother motion, better video-action alignment); diverse data beats repetitive data at equal hours.
- Actions get Savitzky-Golay smoothing after 2× upsampling, which adds a little low-pass between the sampler and the robot.
- The unseen-verb DROID tasks ("fan the burger", "orient the mug so the handle is to the right", "elevate the yellow block to the highest platform") are a ready-made list of prompts with spatial and manner content.

**What it means for the thesis.** The IDM factorisation gives a clean causal story to test: if actions follow the video, a modifier should change the predicted video first (at early steps, in video tokens) and the actions only through it. E5 can test this directly by probing video tokens against action tokens across steps. The paper never measures how much language changes behaviour. CAG [1] and ReSteer [2] suggest it may be weak, which matches X6 ("now" moves actions as much as real modifiers).

---

## Language following and steerability in VLAs

### [1] When vision overrides language: evaluating and mitigating counterfactual failures in VLAs, with CAG (Fang, Feng, Jing, Liu, Yang, Wei, Szafir, Ding, CoRL 2026, arXiv 2602.17659)

**What it does.** It names the *counterfactual failure*: under an instruction the scene was not trained on, the VLA executes the scene's well-learned task anyway (a vision shortcut). It builds LIBERO-CF (spatial, object, long-horizon and OOD suites) and two metrics: *grounding* (the gripper touches the instructed object) and *success*. Each is split into Faithful (did the instructed task) and Biased (did the training task instead).

**Key evidence.**
- With language removed, VLAs still succeed on LIBERO: OpenVLA-OFT 69%, π0.5 52%, π0 19% average. Vision alone carries most of the task.
- Under counterfactual instructions, grasp-position heatmaps for π0.5 split between the instructed object and the training object. With no instruction they centre on the training object.
- Removing the training-task object raises grounding from 39% to 64% and doubles success (20% to 40%).

**Method: Counterfactual Action Guidance (CAG).** a = a_uncond + ω(a_cond − a_uncond), applied to the final action chunks.
- The training-free variant (TF) drops the language input to get the unconditional branch.
- The VA variant trains a separate vision-only policy for that branch, which works better.
- ω = 1.5 for π0 and π0.5, 3.0 for OpenVLA-OFT. Larger ω helps grounding but hurts manipulation accuracy.
- **CFG-style language dropout during training (R2) makes things worse:** it weakens conditioning.
- Results: π0.5 grounding goes from 30.8% to 46.3% with VA-CAG. In the real world, on a DROID-style Franka, VA-CAG improves grounding by 9.4% and success by 17.2%.
- On left/middle/right among identical cups, π0.5 reaches only 20–30% grounding on the under-trained positions.

**Relevance.**
1. DreamZero already runs CFG, but only on video, and its negative branch is Wan's quality prompt, not an empty prompt. So E1's "strength" mixes quality guidance with language guidance. The paper gives a clean decomposition to test: *language guidance* (cond vs empty prompt) against *quality guidance* (cond vs the Wan negative).
2. The cheapest missing control in our project is the **vision-only run**: DreamZero with an empty instruction (and with a counterfactual one) in our three scenes. If it still places the object most of the time, the modifiers are fighting a strong visual prior. That would explain the X6/X8 picture (no directional effect for w ≤ 10, and the neutral word moves actions as much as real modifiers).
3. Action-space CAG for DreamZero: guide the action velocity with (cond − empty-prompt). The server already runs two branches. The actions currently take only the cond velocity, so this is one line in the guidance mix.
4. Their spatial suite (left/middle/right identical objects) is exactly the probe set E5 needs for "where" modifiers. Our place_left and place_right modifiers are this test in miniature.

### [2] ReSteer: quantifying and refining the steerability of multitask robot policies (Chen, Tian, Wang, Joffe, Lin, Chen, Karamcheti, Xu, RSS 2026, arXiv 2603.17300)

**What it does.** Defines *steerability* as following a *new* instruction issued mid-execution from any state, and measures it exhaustively. In one scene, run task i, switch the prompt to task j at sampled timesteps, and repeat 10 times per (state, prompt). The steerability coverage ratio is |states steerable both ways| / |states where either task succeeds|. On LIBERO-Goal every VLA has saturated single-task success (> 90%) but poor steerability: OpenVLA-OFT 0.25, MolmoAct 0.30, π0.5 0.40. Steerability falls the later in the episode the switch happens.

**Key idea: CMI as a rollout-free proxy.** I(A; L | S = s) = H(A | s) − H(A | s, L), estimated with Gaussian KDE over action samples drawn under each prompt at a fixed state. It equals the JS divergence between the instruction-conditioned action distributions. Pinsker then gives SCR ≤ Pr[CMI ≥ ε²/2], so low-CMI states are "instruction-blind". CMI correlates with true steerability across checkpoints (r = 0.74; above 0.9 within the π0.5 family).

**Fix (data, not inference).** Stage-aware steering data: segment demos into pre-grasp / transport / place, connect a source-task state to a stage-matched target-task state by interpolation, record successes. This is followed by self-refining BC on the policy's own successful switches. Result: +8.8% from the generated data and about +11% in total; real-world steerability 2.2×. A CAST-style relabelling baseline helps less.

**Relevance.**
1. **Our screen (X6) is already a CMI experiment.** It holds fixed recorded states, many prompts and several seeds per prompt. Computing CMI per state and per phase from the existing X6 actions costs nothing and gives a principled version of our ad hoc "seed-spread units". Prediction from X6: CMI is near zero pre-release and highest in approach.
2. Its segmentation into pre-grasp / transport / place is the same as our `carry_phase` phases. Its finding that switching gets harder later in the episode matches our finding that modifiers do nothing after grasp.
3. In DreamZero a prompt change resets the video history (`current_start_frame = 0`). So "switch mid-episode" is really "restart the WAM from this frame with a new prompt". DreamZero may therefore be *more* steerable mid-episode than a VLA, because it re-imagines from scratch. That is a cheap closed-loop comparison against π0.5-DROID in the same scenes.
4. Use CMI as the E5 falsification baseline: a probe should not read a modifier at states where the policy's action CMI is ~0, unless the modifier is represented but not acted on. Both are interesting, and the second is the "internal but unused" case the thesis cares about.

### [5] Learning what to say to your VLA: mostly harmless VLA steering (Jeong, Swamy, Bajcsy, CoRL 2026, arXiv 2606.12299)

**What it does.** Treats language as the *action* of an outer MDP: a language feedback policy (LFP, Qwen3-VL-4B with LoRA) picks a string at each replanning step, and the frozen VLA (π0.5-LIBERO in simulation, π0.5-DROID on hardware) executes it. The search space is made tractable in three phases:
1. **Narrate.** Molmo2 captions 50 rollout videos per task; SFT on those captions gives a prior over subtask strings.
2. **Search.** GPT perturbs whole narration sequences (N = 16); closed-loop rollouts estimate each sequence's improvement Δ over repeating the task string; rejection fine-tuning on the best ones.
3. **Conformalise.** An improvement head ψ(o0, ℓ) predicts Δ. A class-conditional conformal threshold on the harmful calibration cases bounds the false-positive rate of steering at α, and the system falls back to the raw instruction otherwise.

**Numbers.** +24.7% in simulation and +65% on hardware for in-distribution tasks. Conformalisation cuts harmful interventions from 39% to 9% (simulation) and from 61% to 2% (hardware). Ten rollouts of language steering match 50 rollouts of direct VLA LoRA fine-tuning, and language steering degrades less out of distribution. Semantically similar strings give very different behaviour, and some behaviours cannot be reached by language at all.

**Relevance.**
1. It confirms that the language-to-behaviour map is brittle and non-monotone. This is the X6 finding (neutral words move actions; paraphrases differ), and it is why X9 includes paraphrase pairs (`lift_high` / `lift_high_alt`).
2. For a WAM, per-chunk language feedback has a hidden cost: each prompt change resets DreamZero's video history. An LFP-style subtask sequence ("reach the cube", "grasp it", "lift it high", "move over the bowl") tests whether the *task prompt* is what drowns out our modifiers. Proposed as X12 below.
3. "Mostly harmless" is the right frame for our steering results: keep_low and lift_high at w = 15 collapse success. Any steering method we report should come with a refusal rule (steer only if a predictor says success is preserved). The E5 probes could *be* that predictor: probe success from activations at chunk 0 under each steering setting.

### [3] Diagnosing compositional generalization in sequential robot tasks (Wang et al., Berkeley, CoRL 2026, arXiv 2607.29687)

**What it does.** Bounds the gap on held-out instruction recombinations by three terms: marginal instruction shift, instruction-compositional shift (familiar factors in unfamiliar combinations), and context–action shift. Tested with a flow-matching policy (frozen DINOv2) on robomimic tasks: pick-and-place (4×4), pick-place-press (4×4×4) and a dependent two-stage task. A stage-wise modular policy removes the compositional term, but not the context shift that inactive factors cause downstream.

**Findings.**
- Full Cartesian coverage is unnecessary. An *orthogonal array* of 16 of the 64 tasks, covering every pair of factor values once, reaches 78.2% OOD success against 78.6% for full training.
- At a fixed budget, OOD success rises with the number of seen *pairs*.
- Sparse training fails because skills are not *routed* by the instruction, not because they are missing. Fine-tuning with one demo per task lifts OOD success from 0.4% to 54.7%.
- Dependent tasks need relational coverage, not just factor diversity.

**Relevance.**
1. **Experimental design for E5.** Our sweep is itself a factor design: scene × modifier family × strength × seed. Pairwise (orthogonal-array) coverage is the cheap way to make a probe dataset where scene, modifier and strength are not confounded. X9 is full factorial for prompts at w5 but only partly crossed with strength. If E5b needs more axes (object position, lighting, camera jitter), use an orthogonal array, not the full product.
2. "Skills present, routing absent" is the most natural reading of X6/X8. DreamZero can lift high: some baseline episodes peak well above the median. But the modifier does not route to that behaviour. A probe test separates the two: is "lift high" readable in activations (routing information present) even when behaviour does not change?
3. Compositional prompts make a clean E5 add-on: does the activation shift for "lift it high *and* approach from the left" equal the sum of the two single-modifier shifts (linear compositionality of directions)?

### [4] Semantic anchoring for robotic action representations (Xu et al., PKU, CoRL 2026, arXiv 2607.13597)

**What it does.**
- **Probe.** It tests whether action-token representations keep the semantic structure of the pretrained VLM. It mean-pools π0's action-token hidden states at layer 10 of 18 and trains two small heads into a shared space, one on those states and one on a *frozen external* text embedding of the instruction (Qwen3-VL-Embedding). The heads use bidirectional InfoNCE. It reports Recall@1 on *task-disjoint* splits (train on 8 LIBERO tasks, test on 2).
- **Fix.** It adds a training-time loss that contrastively anchors mid-layer action features to a frozen video-grounded text encoder (EgoHOD). A shared/private decomposition (domain separation networks) lets execution detail stay in the private channel. All extra modules are discarded at inference.

**Findings.**
- Alignment falls sharply early in fine-tuning and never recovers to the pretrained 62.7%.
- In-distribution success rises monotonically, while OOD success (LIBERO-Pro) tracks alignment (Spearman 0.94).
- Per trajectory, cosine alignment is higher in successful rollouts than in failed ones.
- Mid layers are best: in a layer sweep on SpatialVLA, k = 10 is best and k = 15 is close, while early and late layers help less.
- Video-grounded encoders beat image-text and text-only encoders as anchors.
- Gains: real-robot π0 rises from 51% to 70% in distribution and from 49.5% to 71% OOD. Gains are largest on position and compositional-task axes.

**Relevance.**
1. **A ready-made E5 protocol for semantic readability.** Pool DreamZero's action tokens (and video tokens) per block. Train linear heads into the space of a frozen text encoder (Wan's own umT5 prompt embedding is already computed by the server, and an external sentence encoder is another option). Report retrieval on *held-out modifiers*: train on {lift_high, keep_low, from_left, slower, ...}, test on the paraphrases and the place_* family. Chance-level retrieval is the natural falsifier. This is stronger than per-modifier logistic probes, because it asks whether the representation organises modifiers by meaning.
2. The "mid-layer peak" prior says to look first at blocks around a quarter to a half of DreamZero's depth (blocks 10–20 of 40). Stage 0 (X10) will test this directly.
3. Per-episode alignment against success gives a cheap diagnostic on existing data: does the cosine between pooled action features and the prompt embedding predict placement in E1/X8?
4. DreamZero is a video model fine-tuned on DROID. The same erosion question applies: does DROID fine-tuning erase Wan's language structure? It could be checked by comparing Wan2.1-I2V base and DreamZero activations on the same prompts. That is a thesis-level question, not a near-term run.

---

## Other world-action models

### [8] Cosmos Policy: fine-tuning video models for visuomotor control and planning (Kim et al., NVIDIA/Stanford, ICLR 2026, arXiv 2601.16163)

**What it does.** Turns Cosmos-Predict2-2B (an EDM latent video DiT on the *same Wan2.1 VAE* DreamZero uses) into a policy with no architectural change. Through *latent frame injection*, proprioception, the action chunk, future proprioception and the value are written as extra latent frames: normalised, tiled to fill an H′×W′×16 volume, and interleaved with camera latents. The sequence is (s, a, s′, V(s′)). One model trains three roles by changing which frames are conditioning and which are targets: policy p(a, s′, V | s), world model p(s′, V | s, a) and value p(V | s, a, s′). There is no history, a single step ahead.

**Planning.** Best-of-N works as follows:
- Sample N action proposals from the policy.
- Predict s′ three times and V five times per proposal.
- Aggregate by "majority mean".
- Execute the best proposal.

The planning model is a copy fine-tuned on rollouts (90% of each batch on world model and value), because the demo-only model is overconfident. It gives +12.5% completion on hard real tasks. LIBERO 98.5%, RoboCasa 67.1%, ALOHA 93.6% as a direct policy. Auxiliary targets (predicting s′ and V) help the policy itself.

**Relevance.**
1. DreamZero has no value head, but it does predict the future video. A **probe on DreamZero's own activations that predicts success** (one of the E5 targets, `placed`) is a value function for free. With it, best-of-N over seeds (the DSRL-style noise is already controllable via `noise_seed`) becomes "imagine N futures, score them with the probe, execute the best". This is the cleanest closed-loop use of E5 probes and a strong thesis result if it raises success. It is listed as X15 below.
2. The value of steering is predicted at the *end* of the chunk (V(s′)). The analogue for DreamZero is to probe the final-step video tokens, not the first-step ones.
3. Cosmos Policy and DreamZero share the VAE, so a single latent-space analysis tool (decoding predicted futures, latent-space distances) works for both.

### [9] Ctrl-World: a controllable generative world model for robot manipulation (Guo, Shi, Chen, Finn, ICLR 2026, arXiv 2510.10125)

**What it does.** An action-conditioned multi-view world model, built from SVD 1.5B and trained on all of DROID (95k trajectories, 564 scenes, 76k successes and 19k failures). It is meant for *policy-in-the-loop* imagination:
- It jointly predicts the two external views and the wrist view (concatenated tokens). The wrist view cuts hallucinated grasps.
- Frame-level action conditioning: each future frame cross-attends to its own Cartesian pose.
- Pose-conditioned memory retrieval keeps sparse history frames, tagged with arm poses, in context.

Rollouts stay coherent for more than 20 s. Imagined success rates rank π0.5-DROID variants in the same order as real rollouts. Fine-tuning π0.5 on imagined successes (generated with rephrased instructions and perturbed starts) raises success by 44.7% on unseen objects and instructions.

**An observation worth quoting.** "Under fixed initial observations and instructions, policy behavior tends to be highly deterministic … rephrasing the instructions" is what creates diversity. This matches our seed-spread finding (pre-release spread near zero) and the X6 finding that wording, not meaning, drives the change.

**Relevance.**
1. **A fourth "environment" for DreamZero-DROID that needs no Isaac assets:** Ctrl-World is trained on DROID cameras and accepts DROID joint/Cartesian actions. Closing the loop DreamZero → Ctrl-World → DreamZero gives a learned-sim evaluation that can be checked against our Isaac numbers. It also gives a second test of whether modifiers transfer (if lift_high works in neither, the problem is the policy, not the renderer). It costs a second model on the GPU. Medium priority, after the RoboLab port.
2. The deterministic-policy finding argues for reporting modifier effects relative to *prompt-paraphrase* spread, not just seed spread. X9 has the paraphrase pairs to do this.

---

## Inference-time steering of diffusion and video models

### [12] FK steering: a general framework for inference-time scaling and steering of diffusion models (Singhal et al., arXiv 2501.06848)

**What it does.** It samples the tilted target p_θ(x0) exp(λ r(x0)) with a Feynman–Kac interacting particle system:
- Run k particles.
- At intermediate steps, score each with a potential G_t built from an intermediate reward, then resample multinomially.
- The product of potentials must equal exp(λ r(x0)).

**Design options.**
- **Potentials.** DIFFERENCE (exp λ(r_t − r_{t+1})), MAX (best intermediate reward so far) or SUM.
- **Interval resampling.** Resample only at a few steps, because consecutive diffusion states barely differ.
- **Intermediate rewards.** Either the reward on the x0-prediction x̂0(x_t), a log-mean-exp over a few samples from p(x0 | x_t), or a *learned* intermediate reward model.
- The proposal can be the base kernel. Continuous-time models use Euler–Maruyama, so stochastic transitions are needed for resampling to create diversity. TDS and SVDD are special cases.

**Numbers.** With k = 4, SD v2.1 plus FK beats fine-tuned SDXL on GenEval with fewer FLOPs, and k = 2 already beats DPO/DDPO fine-tunes. It raises a text-diffusion model's toxicity rate from 0.3% to 64.7% with k = 8 (attribute control without gradients).

**Relevance.**
1. DreamZero's sampler is a deterministic ODE (UniPC) given the initial noise. FK therefore needs either (a) particles that differ only in initial noise, which reduces to best-of-N with early pruning, or (b) a stochastic proposal: add fresh noise at a resampling step, which is the same operation as FRS's partial re-noising. The E6 controls (`inject`, `sampler`, `n_steps`) already make (b) possible: run the first m steps for k seeds, score, re-inject the best intermediate latent with extra noise, and continue.
2. The reward for DreamZero can come from three places:
   - **Predicted actions:** the x̂0 action chunk at step m, e.g. TCP height via kinematics for lift_high.
   - **Predicted video:** an x̂0 latent decoded or probed.
   - **An E5 probe on activations:** a learned intermediate reward, exactly the FK "learned rφ" option.
   This turns E5 into a steering tool.
3. FK is the principled form of what E4's third branch tried to do with guidance. If guidance at w ≤ 10 does nothing directional (X8), particle selection on a direction-specific reward is the obvious next control. It cannot leave the model's support, which addresses the keep_low collapse. Listed as X14.

### [13] CVG: compositional video generation via inference-time guidance (Shaulov et al., arXiv 2605.14988)

**What it does.** Frozen text-to-video models (Wan2.2-14B, CogVideoX-5B) often get direction and relation wrong ("a dog turning left" turns right; "walks away from the car" walks towards it). CVG uses the generator's own *cross-attention maps of the entity tokens* as a grounding signal:
- It extracts A^(k)_{t,ℓ,h} ∈ R^{F×H×W} for the subject tokens ("dog", "ball"), *never* the relation token.
- An aggregation module, a frozen VLM and a trainable head classify the relation (left/right/above/behind/towards...).
- At inference, the cross-entropy to the target relation is backpropagated to the latent, z′ = z − η∇L, **only in the first 8 denoising steps**, where coarse motion and layout form. It extends to temporally localised and autoregressive multi-segment constraints.

**A key control: composition leakage.** A classifier on attention maps can read the relation word's trace in the text pathway, not the visual arrangement. They prevent this with *dual inversion*: each real video is inverted once with the correct relation prompt and once with a wrong one, both labelled with the true relation. The classifier then has to use the visual grounding.

**Relevance.** This is the closest prior work to E4 and E5 on the same model family (Wan).
1. **Leakage is the central threat to E5.** The modifier text enters every DiT block through cross-attention, so a linear probe at almost any block will decode "lift_high vs none" from the text pathway alone. That shows nothing about the plan. E5 needs a CVG-style control:
   - **(a)** Train probes to predict the *behaviour* (planned lift height, approach side) under a *fixed* prompt, using natural seed variation.
   - **(b)** Report the prompt-decoding probe only alongside a "wrong-label" control: states generated under prompt A but relabelled with the realised behaviour.
   The plan already lists a leak control; this makes it the main design constraint.
2. **Cross-attention maps of the object tokens** ("cube", "bowl") are a better probe site for "where" modifiers than pooled block outputs. They give the spatial map of where the model grounds the object in each predicted frame. Recording them needs a server hook on the cross-attention softmax for a few token indices, which is cheap. Proposed as part of E5b.
3. Early-step-only guidance matches our step-mask findings (the first passes matter most). CVG-style gradient guidance on DreamZero needs backprop through the 14B DiT for 1–3 steps. That is heavy on 2× RTX PRO 6000 but possible with activation checkpointing. A gradient-free alternative is FK/best-of-N on the same classifier (X14).

### [14] Pulling the REINS: training-free safety alignment of video diffusion models via representation steering (Kundu, Dutta, Bose, Balachandran, Roy-Chowdhury, arXiv 2606.17257)

**What it does.** Finds a single direction in DiT hidden states that separates safe from unsafe generations, and adds it at inference.

**Calibration.**
- Generate N videos and label each with a classifier.
- For each block l, mean-pool the hidden state over all tokens, then average over the *early* denoising iterations (first fraction α) to get one vector r_l per video.
- Supervised PCA (HSIC with a label kernel) gives the top eigenvector δ_l of R_lᵀ H K_YY H R_l, and the SPCA eigenvalue mass measures how linearly accessible the label is at each layer.

**Steering.**
- Add λδ to every token at one block, during the first half of the steps.
- **Apply it to both CFG branches**: steering one branch only breaks quality.
- Use **per-channel norm preservation**: rescale each channel back to its original token-wise ℓ2 norm, which keeps the activation statistics later blocks expect.
- λ follows a power law in the model's characteristic scale ρ = E[‖h̄‖ cos(h̄, δ)] (exponent about 1.3).

**Findings.**
- Linearly decodable information *rises monotonically with depth*, but steering works best at *intermediate depth (~50%)*. Early layers have no composed features, and late layers collapse generation.
- Rank 1 is enough; extra components add inter-category noise.
- SPCA on the noise latent x_t (PolyJuice-style) fails for video models, while the same SPCA on hidden states works.
- Mean safety gain is +0.22 across 9 models, Wan2.1-1.3B and Wan2.2-TI2V-5B included.

**Relevance.** This is the most directly reusable method in the list.
1. **Our recorded pooled activations are REINS's r_l.** `act_{video,action,state}_mean` per (branch, step, block) is the same object. So SPCA directions can be computed *now*, from E1 and X8 data, for labels we already have: placed, lift height above or below median, grasp_attempts > 1, approach side. That is the "natural-variation write direction" from the plan, with a method attached.
2. Their depth finding gives E5a a second axis. Report both *where a label is readable* (probe R² or SPCA mass per block) and *where writing it works* (the steering sweep). Expect them to differ, with readable late and writable at mid depth (blocks around 20 of 40).
3. Implementation notes for a DreamZero write hook:
   - Add the vector to both CFG ranks (rank 0 cond and rank 1 neg).
   - Apply it only on the first half of the executed passes.
   - Use per-channel norm preservation.
   - Choose λ from ρ, not by search.
   - Steer video tokens and action tokens separately, since it is not known which carries the plan.
4. Their noise-space result predicts that E6-style noise steering (DSRL/FRS on the 112k-dimensional video noise) will be weaker than hidden-state steering for semantic properties. That is a direct comparison the thesis can make: B1/E6 against X13.

---

## Rewards, representations and context

### [15] Robometer: scaling general-purpose robot reward models via trajectory comparisons (Liang, Korkmaz et al., RSS 2026, arXiv 2603.02115)

**What it does.** A reward model on Qwen3-VL-4B, trained on RBM-1M: a million trajectories from 21 embodiments plus human video, simulation and *failed* rollouts.
- **Progress:** learned `prog` tokens interleaved after each frame give per-frame progress, as a 10-bin categorical target with expected value, plus a per-frame success head.
- **Preference:** a `pref` token after two videos predicts which better completes the instruction.

Preference pairs come from real failures, video rewinding and cross-task swaps. The comparison loss lets failed trajectories train the model without absolute labels, and it helps even on expert-only data. Results: +14% reward rank correlation over baselines on OOD scenes, 32% better success/suboptimal separation, and 2.4–4.5× downstream gains (online and offline RL, data filtering, failure detection). Weights are public.

**Relevance.**
1. **A dense, language-conditioned metric for our rollouts.** "Placed" is binary, and our modifier metrics are hand-built (lift cm, approach side). Robometer's preference head can score *instruction-following for arbitrary modifiers*, e.g. which of two rollouts better matches "lift the cube high, then put it in the bowl". That gives a modifier-agnostic, paired comparison for X9 and beyond, and a check on our hand metrics. Run it on the external-camera MP4s we already save. CPU or 1 GPU, offline.
2. As an FK reward on *decoded predicted video*: decode DreamZero's video x̂0 at step m and score progress. It is slow (VAE decode plus a 4B VLM per particle) but needs no training.
3. Its "prog token" design is a template for a probe head on DreamZero: a per-frame progress readout from video tokens.

### [16] PRTS: primitive reasoning and tasking system via contrastive representations (Zhang, Zhao et al., TeleAI, arXiv 2604.27472)

**What it does.** Pre-trains a VLA (4B, 167B tokens) with *goal-conditioned contrastive RL* alongside behaviour cloning. Language instructions are goals. The inner product φ(s, a)ᵀψ(l) approximates log discounted goal occupancy, i.e. a Q-value for reaching the instruction's goal, learned without reward labels.
- Because every timestep of a trajectory shares its language goal, the single-positive CRL objective becomes multi-positive with *temporal weighting* (later steps weigh more, standing in for geometric future sampling).
- Two extra token blocks (`CRL_action`, `CRL_goal`) and a role-aware causal mask give the embeddings in the same forward pass, without changing the BC loss.
- SOTA on LIBERO / -Pro / -Plus, SimplerEnv and 14 real tasks. The largest gains are on long-horizon tasks, novel instructions and recovery.

**Relevance.**
1. A *probe target* we have not used: **goal reachability**. The PRTS critic is a bilinear probe between state-action features and an instruction embedding. On DreamZero, fit a bilinear (or low-rank) probe between pooled action/state tokens and the prompt embedding, with temporally weighted positives. It shows whether DreamZero internally tracks progress towards the *instructed* goal. It sharpens the anchoring-paper probe [4] by making it time-aware.
2. If such a probe works, the modifier question becomes measurable: does "lift it high" change the reachability geometry (the goal embedding moves) or only the action tokens?

### [17] RoboTTT: context scaling for robot policies (Jiang, Chebotar et al., NVIDIA GEAR, arXiv 2607.15275)

**What it does.** Adds test-time-training layers (fast weights updated by gradient steps on a key→value MSE, during both training and inference) after the attention layers of GR00T N1.7's DiT action head. Attention works within a timestep and TTT works across timesteps. This extends visuomotor context to 8K timesteps at constant inference cost. Training details:
- A tanh gate initialised at 0.001 preserves the pretrained model.
- *Sequence action forcing* samples the noise level independently per chunk (needed for stability).
- Truncated BPTT carries fast weights across segments.

**Capabilities.**
- One-shot imitation from an in-context *human video* (6/10 trials; baselines 0).
- DAgger distillation gives on-the-fly improvement (+36%).
- Robustness to perturbation: 83% against 53%.
- It completes a 5-minute, 10-stage assembly.
- Closed-loop performance rises steadily with pre-training context length (8K beats 1K by 62%).

**Relevance.**
1. DreamZero's context is short (about 6 s of visual memory), and our modifier channel is language only. RoboTTT shows that *context* can carry task information that overrides the default behaviour. For a WAM the analogue is **visual-context steering**: seed DreamZero's KV cache with frames from an episode where the cube was lifted high, then continue with the base prompt. Does the imagined future copy the demonstrated style? It needs only a server option to prefill history from a recorded episode, which the prompt-reset path already does with real frames. Speculative but cheap. Listed as X17.
2. Sequence action forcing echoes DreamZero's teacher forcing (independent timesteps per chunk). It is a reminder that DreamZero's *chunk-level* noise is the one thing that varies across chunks, so B1 should separate the first chunk from later ones.

---

## Interpretability method

### [18] Manifold steering reveals the shared geometry of representation and behavior (Wurgaft, Rager, Kowal et al., Goodfire/Stanford, arXiv 2605.05115)

**What it does.** Tests whether the *geometry* of activations causally shapes behaviour.
- **Activation manifold.** PCA to 64 dimensions, take concept centroids (e.g. all prompts whose answer is "Wednesday") and fit a cubic spline through them.
- **Behaviour manifold.** Fit the same kind of spline through the output distributions, mapped to Hellinger space (√p).
- **Comparison.** Geodesic distances on the two manifolds are nearly isometric (r = 0.89–0.999 on weekdays, months, letters and ages in Llama 3.1 8B), while straight-line activation distances are not (r = 0.36–0.89).
- **Steering.** Interpolating along the activation manifold gives outputs that move along natural behaviours (Monday → Tuesday → Wednesday). Linear (diff-in-means) steering cuts through off-manifold regions: unnatural mixtures, mass on "other", teleporting.
- **Pullback.** Optimising activation paths so that outputs follow the behaviour manifold recovers the activation manifold's curvature. Steering becomes "find the geodesic under the right metric", not "find the direction".
- **Video world model (Mountain Car).** In a recurrent next-frame model, the encoder's position representation is a curved manifold. Manifold steering moves the predicted car smoothly; linear steering makes it jump or blur. Pullback from the behaviour manifold converges onto the activation manifold.

**Relevance.**
1. **The right frame for continuous modifiers.** Lift height, approach side and speed are continuous behaviour variables, like the car's position. The plan is three steps:
   - Fit a behaviour manifold from natural variation in E1/X8/X9: centroids of activation by realised lift-height bin (or approach-angle bin).
   - Test isometry: do activation geodesics track behaviour distances?
   - Steer along the spline, not along a single SPCA/diff-in-means vector.

   This is the natural sequel to REINS-style linear steering (X13), and it predicts *why* keep_low collapses at high w: a large linear step leaves the manifold.
2. **A test that is cheap with existing data.** For E1 (strength is a 1-D sweep: 1, 3, 5, 7), check whether the activation centroids per strength lie on a curve whose arc length tracks behaviour change (success, lift, speed). This is a strength-manifold version of E5's strength-transfer test.
3. Our pooled-by-(branch, step, block) records are exactly the per-input activation vectors their method needs. Spline fitting is CPU work.

---

## Environments and evaluation

### [19] PolaRiS: scalable real-to-sim evaluations for generalist robot policies (Jain, Zhang et al., RSS 2026, arXiv 2512.16881)

**What it does.** Builds evaluation scenes from short phone videos of real scenes:
- 2D Gaussian splatting supplies appearance and mesh extraction supplies collision geometry, with automatic articulation and generated 3D objects.
- The result is imported into Isaac Sim with default physics.
- The DROID platform has wrist cameras, which rules out SIMPLER-style green-screening; splats handle the wrist camera.

**The step that matters for us: co-training.** The environments do *not* correlate well with the real world out of the box. Each policy is co-fine-tuned for 1k steps on about 350 simulated teleop demos from 15 *disjoint* scenes. This aligns visual features without teaching the evaluation tasks, after which evaluation is zero-shot in unseen PolaRiS scenes.
- Real-to-sim correlation: Pearson r = 0.9 across policies, r = 0.98 against RoboArena.
- LIBERO scores and training MSE correlate poorly.
- Ctrl-World video-model evaluation produces heavy hallucinations during contact and mis-ranks policies.

**Relevance.**
1. Our three scenes come from the same author line (sim-evals / DROID-sim), and we run DreamZero *without* co-training. So our absolute success rates (E1: 22/30 at w5) are not real-world estimates. Our claims are *relative* (modifier vs none, paired seeds), which are much less exposed to the visual gap. The thesis should say this explicitly.
2. It tempers the Ctrl-World idea above: as an evaluator of contact-rich behaviour it is unreliable. Keep it as a curiosity, not an environment.
3. The six PolaRiS DROID tasks are the cheapest way to more scenes in the same stack (Isaac Sim 5.1 needs a 6.x port like ours). The plan's environment table already lists them.

### [20] MolmoSpaces: a large-scale open ecosystem for robot navigation and manipulation (Ai2, arXiv 2602.11337)

**What it is.**
- More than 230k indoor scenes: 120 hand-crafted, 12k procedural houses, 110k with Objaverse objects, 110k LLM-generated multi-type scenes, and a digital twin.
- 130k objects, 48k of them manipulable, with 42M validated grasps.
- Simulator-agnostic: MuJoCo, Isaac Sim and ManiSkill, with per-simulator pass rates.
- MolmoSpaces-Bench has 8 zero-shot tasks: navigate-to, pick, pick-and-place, place-next-to, place-by-colour, open, close and open-door.

Sim-to-real R = 0.96 (ρ = 0.98) with *no* fine-tuning on benchmark data. It reports sensitivity to **prompt phrasing**, initial joint pose and camera occlusion, strongest in earlier-generation VLAs.

**Relevance.**
1. **The scale answer to "find more environments".** Procedural scenes with annotated objects give the scene randomisation E5 needs (object identity, position and distractors vary, so probes cannot memorise the scene). The Isaac path exists, but DROID-Franka support and camera placement need checking. Its "pick-and-place-next-to" task gives native "where" relations, matching our place_left/right modifiers.
2. Its prompt-phrasing sensitivity result is independent confirmation of X6. It also suggests a small paraphrase-robustness experiment: the same task with 5 paraphrases × seeds. X9 covers part of this.

---

## Noise-space steering (the E6/B1 family)

### [10] DSRL: steering your diffusion policy with latent space reinforcement learning (Wagenmaker, Nakamoto, Zhang, Park, Yagoub, Nagabandi, Gupta, Levine, arXiv 2506.15799)

*Read earlier this session; notes condensed from that read.*

**What it does.** It treats the initial noise of a frozen diffusion/flow policy as the RL action. The policy is absorbed into the environment, and SAC learns π(w | s) over noise. DSRL-NA (noise aliasing) trains two critics, Q_A over actions and Q_W over noise, and distils one into the other, which lets it use off-policy action data. It is sample-efficient and needs no weight updates. On π0 the action noise has about 1,600 dimensions, tiled from a small latent. Its own stated limit: steerability is bounded by how spread the base action distribution is, so a concentrated policy has little to steer.

**Relevance.** DreamZero's action noise is small (24×32, 8 channels used) and actions follow the video. The video noise is 112,640-dimensional. DSRL on action noise should therefore be weak for DreamZero, and B1 tests that premise. LoRN [N2] since confirmed it on DreamZero-14B (see below).

### [11] Improving robotic generalist policies via flow reversal steering (FRS) (Tang, Chen, Wagenmaker, Finn, Levine, arXiv 2606.13675)

*Read earlier this session; notes condensed.*

**What it does.**
- It inverts a target action through the flow by Euler reversal, a_{t−h} = a_t − v·h, to get a noise ε̂. In π0.5 this uses 10 steps.
- It then regenerates from ε̂, optionally after partial forward re-noising.
- Reconstruction is approximate by design. The output is an *in-distribution nearby mode* of the target, which can be used to project human or out-of-support actions onto the policy's manifold.
- In-distribution actions map to smaller-norm noise.
- Fewer inversion steps give more displacement but a higher log-density ratio; they compared 5, 10, 50 and 100 steps.
- The partial re-noising level is sensitive to tune.
- Related work: UniSteer inverts human actions; GenPO.

**Relevance.** E6 tests whether DreamZero's sampler is invertible enough for this. Our variants:
- **Euler-16/32:** the FRS setting.
- **Production UniPC with recorded inputs:** the deployed sampler.
- **Video and action jointly:** the WAM-specific part.

The round trip is measured against seed-to-seed spread. FRS's point that inversion need *not* be exact (projection, not reconstruction) means the E6 falsifier is about usefulness, not identity. A round trip within seed spread is enough.

### [11b] StressDream: steering video world models for robust policy evaluation and improvement (Seo, Veer, ..., Pavone, Bajcsy, CoRL 2026, arXiv 2606.00267; in the thesis bibliography)

**What it does.** It optimises the *initial noise* of a diffusion world model so that imagined futures show a text-specified high-impact event ("the coffee beans spill", "a collision occurs") while staying plausible.
- **Semantic objective:** log p(yes) − log p(no) from Qwen-VL on the generated video.
- **Plausibility objective:** keep the noise in the Gaussian *typical set*, using norm concentration (‖ε‖ near √D), blockwise isotropy (the empirical covariance of random-permutation sub-vectors near I) and spectral whiteness (flat binned power spectrum).
- **Gradient:** score-distillation approximation, ∇_ε C ≈ β∇_o C, so there is no backprop through the sampler.

It was tested on Ctrl-World/DROID (D = 57,600) and a driving world model. Failure-detection recall rose from 54% (nominal) and 71% (best-of-10) to 94%. Choosing actions robust to steered failures raised a π0.5 VLA from 39% to 71%. Without the plausibility term, optimised noise drifts out of distribution and the videos become implausible. Classifier guidance during denoising was the weaker alternative.

**Relevance.**
1. **The typical-set statistics are ready-made E6 diagnostics.** Beyond the norm ratio that `analyze_inversion.py` already reports, test the *inverted* noise for isotropy and spectral whiteness. Inverted noise that passes the norm test but is spatially structured (for instance, it keeps the scene layout) is exactly what FRS's "in-distribution nearby mode" predicts. This is a cheap analysis add-on.
2. Its pipeline (noise optimisation, VLM judge, typical-set regulariser) is the gradient version of what LoRN does with RL. For DreamZero, the judge could be Robometer or an E5 probe, and the action-relevant noise is the video noise (see LoRN).
3. "Stress-testing a WAM's own imagination" is a thesis-relevant evaluation idea. Optimise DreamZero's video noise towards "the cube is dropped", then check whether the *actions* also change: does an imagined failure carry through to the action tokens? This tests the IDM-coupling claim causally.

### [N2] LoRN: low-rank noise steering for generative robot policies (Liu, Anwar, Zhao, Pouya, Chang, NVIDIA, arXiv 2611.23628)

*Not in the thesis bibliography. Found while searching; it should be added. It is the closest published result to B1.*

**What it does.** RL over the initial noise of frozen WAMs and VLAs, made to scale:
- A small SAC actor outputs u ∈ R^r.
- A fixed random projection P lifts it to a direction d.
- The noise is z = √(1−s²)ε + s√N·d, a mix with a fresh Gaussian that preserves the expected squared norm.
- A random rank-r slice misses the high-advantage region with probability at most (1−p)^r. Rank 32 is enough, and 256 adds nothing.

**The findings that matter most for us** (on **DreamZero-14B**, DreamZero-5B and Cosmos3-Edge):
1. **Actions are more sensitive to video noise than to action noise.** A reward-free probe (resample one noise input, measure the action RMS change) gives several-fold larger changes from video noise on all three WAMs. This is our hypothesis H8, measured on the same model.
2. **Video-noise steering beats action-noise steering.** Across 10 model–task pairs it adds +26.2 points against +7.1 for DSRL on action noise. DreamZero-14B on four **RoboLab** tasks went from 66/25/42/49% to 84/70/83/72% (MustardInLeftBin, MarkerInMug, ButterAboveRaisin, StackYellowOnRed).
3. **Tolerated noise-norm band.** Cosmos3-Edge fails outside 0.95–1.05× the typical norm. **DreamZero-14B is tolerant: it holds success from 0.1× to 1.2× and fails by 1.5×.** DSRL's sampler produced 0.003× norm on Cosmos video noise and zero success.
4. Policies trained in an Isaac Lab real2sim reconstruction transfer to a physical YAM station without real training. Steering composes with SFT.

**Relevance.**
1. **B1 becomes a replication.** It is still worth running (different scenes, different metric: behaviour features, not just success), but the result is now expected. H8 in the log should cite LoRN as prior evidence.
2. DreamZero's wide norm band means E6's norm-ratio check is a weak plausibility test for this model. Isotropy and spectral tests (StressDream) carry more information.
3. **DreamZero-14B runs on RoboLab in Isaac Lab in their stack.** That supports porting RoboLab as the next environment set (plan section "Environments"). Their four tasks with known base rates are a sanity target for our port.
4. **A steering comparison the thesis can own:** at equal budget, compare video-noise RL (LoRN), hidden-state directions (REINS/X13), manifold steering (X16) and particle selection (FK/X14). Score each on success *and* on a modifier-specific objective such as lift height. LoRN optimises task success only; nobody has steered a WAM towards a *specified style* through noise.

---

## Recent work on the thesis question itself (WAM interpretability, 2026)

*None of these are in the thesis bibliography. All are from July–November 2026 and should be cited; the first two overlap heavily with the thesis.*

### [N3] Steering robustness into world action models via mechanistic interpretability and optimal control (Hong, Skifstad, ..., Chou, Georgia Tech, arXiv 2607.14943)

**What it does.** Mechanistic analysis and activation steering on three WAMs: Cosmos-Policy 2B, DiT4DiT and LingBot-VA. It targets robustness features: camera pose, initial gripper position and Gaussian image noise.

**Separability test.**
- Mean-pool block activations over tokens and action-chunk steps.
- Compute contrastive differences d_k = x̄⁺ − x̄⁻.
- PCA on the d_k; project onto the **top 3 PCs**; fit a linear SVM; report the hinge loss (0 is separable, 1 is chance).
- They note that in the full space N ≪ D makes anything separable, hence the 3-PC projection.

**Findings.**
- Separability is task- and architecture-dependent: strong in Cosmos-Policy (perfect by block 1–2) and DiT4DiT, weak in LingBot-VA.
- Some task pairs share directions, so directions transfer across tasks.
- **Separability predicts steerability.**

**Steering methods.**
- **ActAdd:** add γ·a_{l,t} at every chunk step. It is open loop and can oversteer.
- **WA-LQR:** a reduced-order LQR inside the DiT. Per (block, step), a streaming randomized SVD of the contrastive directions gives a basis V (d_z ≪ d_x). Jacobian dynamics of each block are projected into that basis, and an independent L-step LQR is solved over the blocks at each denoising step, tracking a feature setpoint. Local linearity is checked by comparing cosine and magnitude of linearised against true block responses.
- Gains: up to +41% success on LIBERO-10 under perturbations, beating prompt steering and open-loop baselines. WA-LQR helps most where ActAdd oversteers.

**Relevance.**
1. **This is the closest published analogue of our E5 → steering pipeline, on smaller WAMs.** DreamZero-14B is not in their set. The thesis contribution has to be clearly different: *semantic modifiers* and *behaviour style* (lift height, approach side, speed) rather than nuisance robustness; a 14B autoregressive WAM; and the closed-loop behaviour metrics we already have.
2. **Their 3-PC SVM hinge loss is a cheap separability score** to add to `probe_blocks.py`, next to ridge R² and AUC. It is comparable to theirs, which makes the "DreamZero is steerable or not" claim citable against their Cosmos-Policy/LingBot numbers.
3. WA-LQR's need for block Jacobians in a 14B model is expensive. ActAdd with REINS-style norm preservation is the first step, and WA-LQR is a later refinement.

### [N4] How do world action models use their imagined futures? Evidence from mechanistic interventions (NeurIPS 2026 submission; several versions on neurips.cc, no arXiv found; read from the listing abstracts only)

**What it does (from the abstracts).**
- **Stage 1, donor swap.** Insert the predicted future from a donor rollout into a recipient rollout, with all other inputs fixed, and recompute the action. On Cosmos 3, donor futures redirect actions *and executed endpoints* almost completely to the donor's (22 states, 6 RoboLab tasks). Cosmos Policy shows a smaller effect (first decision state of the 10 LIBERO-Long tasks).
- **Stage 2, pathway.** Restoring the recipient's attention *keys and values at the predicted-future token positions* removes 83–88% of the steering on Cosmos 3.
- Cosmos Policy responds mainly to camera-visible robot motion; robot-only or object-only pixels do not reproduce the effect.
- Framing: generated futures are causally active control signals, not passive predictions.

**Relevance.** This is *the* thesis question (do WAM actions read the imagined video?), answered for Cosmos 3 and Cosmos Policy but not for DreamZero.
- DreamZero is the model where the claim is most explicit (the IDM factorisation, "failures are video failures").
- Our E6 inject machinery already supports a donor swap. Store the final video latent from rollout A, then inject it as fixed video for B's action denoising. That needs one new option: clamp the video stream to a stored trajectory while denoising actions.
- KV restoration at video-token positions is the cross-attention-level version, and our hooks are already in the attention path.

Proposed as **X18 (imagined-future donor swap on DreamZero)**, the highest-value new experiment from this reading. It directly tests H-level claims, and it is publishable relative to [N4] because DreamZero is autoregressive with real-frame KV replacement.

### [N5] Related WAM papers found in the same search (abstract-level unless noted)

- **Fast-WAM (arXiv 2603.16666), read.** Asks whether WAMs need test-time future imagination at all. Notes below.
- **ProWAM: progress-conditioned future utilisation for WAMs (arXiv 2609.06578), read.** Modulates attention to future latents by task progress. Notes below.
- **RolloutFaith: auditing persistent internal interventions in visual world models (arXiv 2609.36843), read.** Notes below.
- **Physics steering with concept-activation vectors in video models (arXiv 2605.24322), read.** Notes below.
- **Physical representations in video encoders (arXiv 2602.07050), abstract only.** Layerwise probing, subspace geometry and attention ablations locate physical variables in large video encoders.

**Fast-WAM: do WAMs need test-time future imagination? (Yuan, Dong, Liu, Zhao, Tsinghua/Galaxea, arXiv 2603.16666).**
- **Setup.** Wan2.2-5B video DiT plus an action-expert DiT (mixture of transformers, shared attention). Variants:
  - *Fast-WAM:* video co-training only; action tokens never attend to future video; inference is one pass with no future video.
  - *Fast-WAM-Joint:* joint denoising, like DreamZero.
  - *Fast-WAM-IDM:* video first, then action.
  - A no-video-co-training control.
- **Finding.** Fast-WAM is close to the imagine-then-execute variants on LIBERO and RoboTwin. Removing video *co-training* costs much more. On their models, the value of video is mostly in *training* the representation, not in imagining at test time. It runs at 190 ms.
- **Relevance.** This is a direct counter-hypothesis to DreamZero's "actions follow the video" story and to [N4].
  - Under Fast-WAM, DreamZero's actions would depend on the video tokens' *representation of the present* more than on the denoised future.
  - Testable with our controls. Hold the video stream at high noise (never denoise it, which is Flash-like) or reuse an unrelated stored video latent, while actions denoise normally. If the actions barely change, DreamZero is Fast-WAM-like.
  - This is the control arm of X18. Together the two give a clean 2×2: real vs swapped future, by denoised vs undenoised future.

**ProWAM: "Learning to use imagination: progress-conditioned future utilization for world action models" (Zhu, Yu, Li, Ma, Li, Shao, Nie, arXiv 2609.06578).**
- **Stage-wise analysis.** A joint WAM was compared with an action-only variant whose action stream cannot see future latents. The action-only variant fails more in *search/transit and approach*. In contact, grasp and place, the future helps less and local evidence matters more. Individual future latents also differ in relevance within a stage.
- **Method.** A self-supervised progress encoder (short-term action–observation plus a long-term Mamba path) gates action→future attention globally and per latent.
- **Relevance.** This predicts the *same phase structure* we found behaviourally: X6 modifiers act in approach and vanish pre-release, and our steering only moves pre-grasp kinematics.
  - Hypothesis H9: DreamZero's actions depend on imagined video mostly in approach. In the X18 donor swap, report the effect by phase.
  - It also explains why "lift high" (a carry-phase behaviour) is the hardest modifier: the carry phase is where the model leans least on the future.

**RolloutFaith: auditing persistent internal interventions in visual world models (Yao, Wang, Huang, Hu, arXiv 2609.36843).**
- **The problem.** In world models, a useful internal edit must persist *after editing stops*, because predictions feed later predictions. It separates Immediate Semantic Gain (repair at the edited step) from Sustained Semantic Gain (retained over later autonomous steps), with events, actions and noise held fixed.
- **Reference Activation Patching.** Patching in activations computed from the *real* observation (an upper bound at that interface) improves later predictions in 9/9 model–task pairs. The gain decays with horizon in 5/9.
- **Fitted editors** (probes, contrastive vectors, LoReFT) recover little and inconsistently.
- **Persistence pathways differ by architecture.** Component restoration shows effects travel through the newest generated frame in DIAMOND, recurrent memory in DreamerV3, and both in STORM.
- **Delayed LoReFT** optimises through four frozen future transitions and helps somewhat.
- **Relevance.** DreamZero replaces predicted frames with real observations in the KV cache after each chunk. So *any internal edit to the imagined video is erased each chunk*, and only its effect on executed actions persists, through the world. Steering must therefore act every chunk; one-shot edits cannot persist.
  - The right closed-loop metric for X13/X16 steering is RolloutFaith-style: measure the effect at the edited chunk and the residual effect on later unedited chunks, through the physical state only.
  - Cheap to add: steer chunks 0–k only, and measure behaviour afterwards.

**Causal physics steering in video world models via concept activation vectors (Alam, arXiv 2605.24322).**
- **Method.** VideoMAE has a "Physics Emergence Zone" of middle layers where plausibility probes peak (layer 5 of 12). The probe's weight vector, used as a concept activation vector added at a PEZ layer, flips IntPhys plausibility judgments in either direction (|α| = 5).
- **Layer specificity.** Injections at layers 6–11 do nothing (flip rate 0.00): readable-and-writable is layer-specific.
- **Subspace findings.** Physics and motion-direction subspaces are orthogonal (90°). The physics subspace is about 2–3 dimensional.
- **Relevance.** Small scale, but the *pattern* (readable at mid-depth, writable only there or earlier, orthogonal to motion direction) is the result shape E5a/X13 should report for DreamZero. Use probe weights as candidate write directions, alongside SPCA and diff-in-means, and compare all three.

---

## Successor and contemporary foundation models (background)

### [7] GR00T 2: scaling robot foundation models for generalization, dexterity and adaptation (NVIDIA GEAR, whitepaper, Dec 2026)

*Read: the overview, agentic visual steering, WAM-native inpainting, RL adaptation and WAMs-vs-VLAs-on-sim sections (136 pages in total).*

**What it is.** DreamZero's productised successor, and a WAM.
- **Backbone:** Cosmos-Predict2.5-2B (not Wan-14B). It uses the frozen Wan2.1 VAE (280 tokens per latent frame per camera at 224×320). Text comes from a frozen Cosmos-Reason1 VLM through cross-attention.
- **Inputs:** a 0.8 s, 5 fps history from up to 4 cameras.
- **Attention:** action tokens attend to *all* video tokens, future frames included ("actions can therefore follow the future the model imagines").
- **Sampling:** one or two video steps and two to four action steps at deployment. *Lightning* swaps to the Wan2.2 VAE (16× spatial).
- **One checkpoint** covers grippers, dexterous hands and a G1 humanoid, the humanoid using SONIC as its low-level controller.
- Pretraining uses 100k hours of egocentric human video, UMI-10K and teleop.
- **RL.** Exploration noise (coefficients-preserving sampling) goes into *action* denoising only; video denoising stays deterministic. "Cached" passes update action tokens from the previous joint pass's video and state K/V, which is architecturally the same as video→action reading through K/V.
- **Visual steering.** "GR00T 2 conditions strongly on fine visual details in its conditioning frames." An agent (System 2) draws grasp and release markers (disc and cross, in the arm's colour) *on the conditioning frame*. This requires 20k-step mid-training on auto-labelled grasp/release events, and it beats language-only steering on long-horizon tasks.
- **WAMs use sim data better than VLAs.** Adding sim demos to real data: GR00T 2 Lightning OOD success goes from 6.7% to 63.3%; π0.5 drops in distribution (40% → 16.7%).

**Relevance.**
1. This is where DreamZero-style WAMs are going: smaller, fewer steps, and a strong dependence on visual conditioning. Probing and steering results on DreamZero-14B should be framed so they transfer. Mechanisms like "actions read future video K/V" are architecture-level and should hold for GR00T 2.
2. **Visual steering is a third steering channel** alongside language and internals. A zero-shot version for DreamZero: draw a marker on the conditioning frame (e.g. a target point left of the bowl) with *no* mid-training, and measure whether placement shifts. The expected answer is "no, it needs mid-training", but the experiment takes an hour and the result is informative either way. It ties to X17 (context steering).
3. When asked "why DreamZero and not GR00T 2", the answer is that DreamZero's weights are open, 14B, autoregressive with real-frame KV, and runnable now. GR00T 2's release status is unclear (secondary sources disagree).

### SONIC: supersizing motion tracking for natural humanoid whole-body control (Luo, Yuan, Wang et al., NVIDIA GEAR, arXiv 2511.07820), and SuperSONIC (Dec 2026)

**SONIC.** Motion tracking as the scalable pretraining task for humanoid control. A policy of 1.2M–42M parameters is trained on more than 100M frames (700 h of mocap) with 21k GPU-hours; performance rises steadily with compute and data diversity. A kinematic planner gives interactive navigation, and a *universal token space* unifies VR teleop, VLA outputs and text/video/music-to-motion generators behind one controller. That makes it a System 1 layer under VLA/WAM System 2s, which is how GR00T 2 drives the G1.

**SuperSONIC** (GEAR, about 18 Dec 2026, secondary sources only; no paper or code found as of this writing). A single RGB vision policy for navigation, stairs, pick-and-place and doors on the G1, with reported real success of 97% (navigation/stairs) and 94% (tabletop picks). It runs at 50 Hz on Jetson Thor.

**Relevance.** Background only. These are low-level controllers, not models with an imagined future to probe. Two ideas transfer:
- The *universal token space* is a clean interface where a WAM's intent becomes motion. If GR00T 2 runs over SONIC, its action tokens are SONIC tokens, which makes "what does the WAM plan" readable in a motion vocabulary.
- Scaling curves in control are a reminder to report how probe and steering effects change with model size (DreamZero-5B vs 14B, both released).

### π1 (Physical Intelligence, announced 16 Dec 2026; secondary sources only, weights private, API beta)

Reported: an 8B Qwen3 language backbone with a vision encoder trained from scratch, and **action-native pre-training** (robot actions, egocentric human video and web data trained together from the start, not bolted onto a VLM). The physical task horizon is 6 min 53 s, against 39 s for π0.7 and 8 s for π0.5, from the company's own evaluations.

**Relevance.** It is not a WAM and cannot be run, but it sharpens a thesis argument. CAG [1], ReSteer [2] and anchoring [4] all show that VLAs built on a VLM lose language grounding during action fine-tuning. π1's "actions from the start" and DreamZero's "video from the start" are two answers to the same problem. A comparison point for the discussion chapter, not an experiment.

### NVIDIA NOCA and OpenAI "Skydive" (not robotics)

Searched as asked. Both are **computer-use agents**:
- OpenAI Skydive is a ChatGPT desktop feature that streams the screen continuously instead of taking screenshots.
- NVIDIA NOCA is an open computer-agent toolkit (sandboxed agent plus target machine, bring your own model; reported 88.1% OSWorld).

Neither bears on WAMs. The only loose connection is the System 2 → System 1 pattern that GR00T 2's agentic steering also uses.

---

## Thesis references not read in full

- **[On-manifold steering] Inference-time on-manifold steering for autoregressive long video generation (Kwon, Lee, Ye, ICML 2026).** Only the ICML listing was found, no arXiv copy. Its abstract: autoregressive generation drifts off the latent manifold through accumulated error, and the method ("on-manifold steering with time reward") pulls temporal latent states back onto the manifold at each step. **Relevance:** DreamZero avoids this drift by replacing predicted frames with real ones each chunk, so long-horizon drift is not our problem. Their tool (a manifold-projection guidance term) is a cousin of the Goodfire spline steering [18] and of the REINS norm preservation [14]: all three keep interventions on the data manifold.
- **[HAS] Highlight-guided attention steering for multimodal-LLM video summarisation (Chu, Lao).** Not found online. From the title: it steers attention towards highlighted frames. Closest to our use is attention steering towards specific video tokens, which is the X18 KV-swap machinery.
- **Cited docs (Isaac requirements, Kempner partitions, the DreamZero repo):** infrastructure, already in use.

---

# Synthesis

## What the literature says about our results so far

1. **Weak and non-specific language effects are the norm, not a bug in our setup.** CAG [1] shows VLAs keep 50–70% success with language removed. ReSteer [2] shows saturated policies with steerability of 0.25–0.40. LFP [5] and MolmoSpaces [20] show phrasing sensitivity, and Ctrl-World [9] notes near-deterministic behaviour that only rephrasing perturbs. Our X6/X8 findings sit squarely in this picture: neutral words move actions as much as real modifiers, there is no directional effect at w ≤ 10, and nothing happens after grasp.
2. **The phase structure is predicted.** ReSteer finds switching is hardest later in the episode. ProWAM finds future latents matter most in transit and approach. Our modifiers act pre-grasp and vanish pre-release.
3. **Behaviour comes from video noise.** LoRN [N2] measured actions as several times more sensitive to video noise than to action noise *on DreamZero-14B*, and steering video noise lifted RoboLab success by 18–45 points. H8 is now prior-supported, and B1 is a replication in our scenes.
4. **Whether actions read the imagined future is open and architecture-dependent.** [N4] says yes for Cosmos 3 (83–88% via future-token K/V). Fast-WAM says the test-time future barely matters for its architecture. DreamZero, the model that claims it most strongly, is untested.
5. **Linear readability ≠ writability.** REINS and the physics-CAV paper find information rises with depth but writing works only at mid-depth. WA-LQR finds separability predicts steerability. Goodfire finds linear steering leaves the manifold.

## Method lessons for E5 and E6

- **Leakage control (CVG [13]).** Text enters every block, so "decode the modifier from activations" is trivially true. E5's main claims must be (a) behaviour-from-activations under a fixed prompt, (b) transfer across paraphrases and held-out modifiers (the anchoring-style retrieval probe [4]), and (c) wrong-label controls.
- **Separability metric (WA-LQR [N3]).** Add a top-3-PC SVM hinge loss next to ridge R²/AUC, for comparability.
- **Direction estimators.** Use diff-in-means, SPCA [14] and probe weights (the physics-CAV paper) as candidate write directions, and compare them in a write sweep.
- **Writing rules (REINS [14]).** Add to both CFG branches, use the first half of the steps, preserve per-channel norm, and set λ from ρ.
- **Persistence (RolloutFaith).** Report effects at edited chunks and after editing stops. DreamZero's real-frame KV replacement means edits must be repeated every chunk.
- **E6 plausibility (StressDream [11b]).** Test inverted noise for norm, blockwise isotropy and spectral whiteness. For DreamZero the norm test alone is weak (LoRN: tolerated band 0.1–1.2×).
- **Experimental design (compositional generalisation [3]).** When adding factors (scenes, objects, positions), use orthogonal arrays, not full factorials.

## New experiments proposed (numbered after X11)

Ordered by value per GPU-hour. The plan file carries the ones to run next.

| ID | Experiment | Why | Cost |
|---|---|---|---|
| **X12** | **Vision-only and counterfactual-prompt controls:** run DreamZero with an empty instruction and with a counterfactual instruction (target the bowl, or a distractor) in our 3 scenes × 10 seeds | CAG [1]: measures how much language matters at all. If empty-prompt success is high, modifiers fight a strong visual prior. It anchors every E4/E5 effect size | ~2 GPU-h; existing sweep runner, prompt field only |
| **X12b** | **Subtask prompting** (LFP-style): chunk-wise prompt sequence "reach the cube" → "lift it high" → "move over the bowl" → "release" | Tests whether the task prompt drowns modifiers. Each change resets history, which is itself a test of mid-episode steerability (ReSteer) | ~3 GPU-h; needs a per-chunk prompt schedule in the worker |
| **X13** | **REINS-style activation addition:** SPCA / diff-in-means / probe-weight directions from E1+X8+X9 pooled activations for (lift-high vs low realised, placed vs not, approach side); add at blocks {10, 20, 30}, first half of steps, both branches, norm-preserving | Write test for E5. The thesis's central steering result. Compare to E4 guidance | Server hook (an add-vector option in `ChunkControl`), then ~6 GPU-h sweep |
| **X14** | **FK / best-of-N on a reward:** k = 4–8 seeds per chunk, score the x̂0 action chunk (TCP height via kinematics) or an E5 probe, keep the best (optionally resample at an intermediate step with re-noise) | Particle steering stays on-manifold. Contrast with keep_low collapse. Uses E6 inject controls | ~4 GPU-h; client-side orchestration, no server change for plain best-of-N |
| **X15** | **Probe as value function:** best-of-N over seeds scored by an E5 `placed` probe on final-step video tokens (Cosmos-Policy-style planning) | Turns E5 into a closed-loop success gain. Strong thesis result if it works | After E5 probes exist; ~4 GPU-h |
| **X16** | **Manifold steering:** fit splines through activation centroids binned by realised lift height (or by E1 strength); steer along the spline vs the chord | Goodfire [18]. Predicts and tests why linear steering collapses | CPU fit plus the X13 hook |
| **X17** | **Visual-context steering:** prefill DreamZero's history with frames from a "lift high" episode (and, separately, a drawn marker on the conditioning frame, as in GR00T 2 visual steering) | RoboTTT / GR00T 2: context as a steering channel distinct from language and internals | Server option to prefill history; ~2 GPU-h |
| **X18** | **Imagined-future donor swap:** (a) clamp the video stream to a stored final video latent from a different rollout while denoising actions; (b) restore K/V at video-token positions; (c) a Fast-WAM control that keeps video at high noise. Report action shift towards donor, by phase | [N4] on DreamZero; Fast-WAM's counter-hypothesis; ProWAM's phase prediction. Most direct test of "actions follow imagined video" | Server option: video clamp from `latent_store` (extends E6 inject); ~3 GPU-h on X6-style recorded states |
| **X19** | **Robometer scoring** of all existing rollout videos (none vs modifier pairs; preference "which better follows 'lift it high'") | Modifier-agnostic, paired instruction-following metric that checks our hand-built metrics | 1 GPU, offline |
| **X20** | **CMI by phase from X6** (ReSteer estimator: KDE over actions per prompt at fixed state) | Free principled version of seed-spread units. Predicts where E5 probes should and should not find usable modifier information | CPU, existing data |

Analysis-only add-ons on existing data: the X20 CMI; the anchoring-style retrieval probe and the 3-PC SVM separability in `probe_blocks.py fit`; SPCA spectra per block (REINS) on E1/X8; StressDream typicality tests on E6 inverted noise.

## Suggested additions to the thesis bibliography

LoRN (2611.23628), Steering robustness into WAMs / WA-LQR (2607.14943), How do WAMs use their imagined futures (NeurIPS 2026), Fast-WAM (2603.16666), ProWAM (2609.06578), RolloutFaith (2609.36843), physics CAV steering (2605.24322), StressDream arXiv id (2606.00267).
