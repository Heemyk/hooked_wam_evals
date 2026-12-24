"""Instrumented DreamZero-DROID policy server (research build).

Drop-in replacement for upstream ``socket_test_optimized_AR.py`` (same RoboArena
websocket protocol, same 180x320 / 3-camera / joint-position contract), plus:

1. **Per-chunk noise control.** Upstream (and vLLM-Omni) reseed with 1140 on every
   chunk, *and* use the same seed for video and action noise. Here the client
   sends ``dz_control = {video_seed, action_seed}``; missing -> upstream default.
2. **Noise logging.** The exact video noise eps_o and action noise eps_a.
3. **Activation hooks.** Forward hooks on every DiT block, recorded only inside
   denoising calls (KV-cache prefill passes are skipped), split by token type
   (noisy video / action / state register), labelled by denoising step, timestep
   and CFG branch. Pooled means by default; full action tokens optionally.
4. **Imagined future.** The predicted video latents per chunk (decode offline
   with the Wan VAE).
5. **Research controls (dz_control).** Guidance strength per query; video clamping
   (record a plan, replay it); session snapshot/restore; and E4 modifier-only guidance,
   a third branch on the prompt-plus-modifier: video velocity
   v_neg + s(v_l - v_neg) + w(v_{l+mod} - v_l), optionally actions a_l + w(a_{l+mod} - a_l).
6. E6 flow reversal (dz_control): per-query sampler (production UniPC + step mask, Euler with
   every step run, or Euler integrated backwards from data to noise), step count, saving the
   final latents (video, action) under a tag, and starting from saved latents instead of fresh
   noise. A round trip is three queries from one restored session state: forward (store A),
   inverse from A (store B), forward from B.

Records go to ``<log_root>/<session_id>/chunk_XXXX.npz`` (written on a background
thread) and the path is returned to the client in ``debug``.

Written against dreamzero0/dreamzero@main (Dec 2026) without GPU access. Run
``--self-test`` on first bring-up to check hooks and determinism.

Run from the DreamZero repo root (so ``groot`` and ``socket_test_optimized_AR``
import):

  cd ~/dreamzero
  CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
      /path/to/sim-evals/server/dreamzero_instrumented.py \
      --model-path ./checkpoints/DreamZero-DROID --port 8000 --log-root /data/dz_logs

nproc_per_node=1 runs cond and uncond CFG branches sequentially on one GPU (fits
on one 80 GB card). nproc_per_node=2 splits CFG across 2 GPUs (≈2x faster); then
only rank 0 (conditional branch) is instrumented.
"""

from __future__ import annotations

import concurrent.futures as cf
import collections
import copy
import dataclasses
import datetime
import enum
import gc
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import tyro

sys.path.insert(0, os.getcwd())  # DreamZero repo root
from eval_utils.policy_server import PolicyServerConfig  # noqa: E402
from eval_utils.policy_server import WebsocketPolicyServer as RoboarenaServer  # noqa: E402
from groot.vla.data.schema import EmbodimentTag  # noqa: E402
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy  # noqa: E402
from socket_test_optimized_AR import (  # noqa: E402
    ARDroidRoboarenaPolicy,
    WebsocketPolicyServer,
    init_mesh,
)

log = logging.getLogger("dz_instrumented")
CONTROL_KEY = "dz_control_arr"
MOD_PROMPT_KEY = "dz_mod_prompt"  # E4's prompt-plus-modifier, carried in the converted obs to every rank
NO_VALUE = -1  # encodes "client didn't set this" in int arrays (rank broadcast, .npz), which can't hold None
CFG_FIXED_POINT = 1_000_000  # cfg_scale travels as round(cfg * 1e6) in the int64 control array


class ClampMode(enum.IntEnum):
    """Video clamping (E2/E3): hold the imagined video to a reference plan so only actions respond."""

    none = 0
    record = 1  # store this query's video latents at each denoising timestep under clamp_tag
    replay = 2  # feed the latents stored under clamp_tag instead of this query's own video latents
    # X18 control (Fast-WAM): every denoising pass sees the video as the initial noise at the first
    # (highest-noise) timestep, so the imagined future carries no information; actions denoise as usual.
    noise = 3


class Sampler(enum.IntEnum):
    """E6: which integrator this query uses."""

    production = 0  # upstream: FlowUniPC multistep, DiT step mask (velocities reused on skipped steps)
    euler = 1  # Euler on the same sigma schedule, model run at every step
    euler_inverse = 2  # Euler from data (sigma 0) back to noise: the input "noise" is final latents


def tag_key(tag: str) -> int:
    """Stable positive 62-bit id for a clamp or snapshot tag (0 is reserved for "no tag")."""
    return int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "little") >> 2 or 1


@dataclasses.dataclass(frozen=True)
class ChunkControl:
    """Per-query research controls. None = not set by the client, so upstream behaviour applies
    (noise seed 1140, guidance strength from the checkpoint config: 5.0)."""

    video_seed: int | None = None
    action_seed: int | None = None
    cfg_scale: float | None = None
    clamp: ClampMode = ClampMode.none
    clamp_key: int = 0  # tag_key(clamp_tag); required unless clamp == none
    # Session branching (used by the clamp arm; checked in X4c): restore the session state saved under
    # restore_key before this query, and/or save it under snapshot_key after this query. Lets
    # several conditions continue from one shared episode history.
    snapshot_key: int = 0
    restore_key: int = 0
    # E4: weight w of the modifier-only direction (v_{l+mod} - v_l); None = off. mod_actions also
    # applies it to the action velocity (a_l + w(a_{l+mod} - a_l)); otherwise video only.
    mod_w: float | None = None
    mod_actions: bool = False
    # E6: integrator, number of steps (0 = checkpoint default, 16), save this query's final latents
    # under store_key, and/or start from the latents saved under inject_key instead of noise.
    sampler: Sampler = Sampler.production
    n_steps: int = 0
    store_key: int = 0
    inject_key: int = 0

    def __post_init__(self) -> None:
        if (self.clamp in (ClampMode.record, ClampMode.replay)) != (self.clamp_key != 0):
            raise ValueError(f"clamp={self.clamp.name}: record/replay need a clamp_tag, other modes none")
        if self.mod_w is not None and self.clamp != ClampMode.none:
            raise ValueError("E4 (mod_w) and video clamping can't be combined")
        if self.sampler == Sampler.euler_inverse and not self.inject_key:
            raise ValueError("sampler=euler_inverse needs inject (the final latents to invert)")
        if self.n_steps and self.sampler == Sampler.production:
            raise ValueError("n_steps applies to the Euler samplers (production keeps its own mask)")

    @classmethod
    def from_request(cls, ctl: dict) -> ChunkControl:
        mode = ClampMode[ctl.get("clamp", "none")]
        key = lambda name: tag_key(ctl[name]) if ctl.get(name) else 0  # noqa: E731
        mod_w = ctl.get("mod_w")
        if mod_w is not None and not ctl.get("mod_prompt"):
            raise ValueError("mod_w needs mod_prompt (the instruction with the modifier)")
        target = ctl.get("mod_target", "video")
        if target not in ("video", "both"):
            raise ValueError(f"mod_target must be 'video' or 'both', got {target!r}")
        return cls(ctl.get("video_seed"), ctl.get("action_seed"), ctl.get("cfg_scale"), mode,
                   key("clamp_tag"), key("snapshot"), key("restore"),
                   None if mod_w is None else float(mod_w), target == "both",
                   Sampler[ctl.get("sampler", "production")], int(ctl.get("n_steps", 0)),
                   key("store"), key("inject"))

    def encode(self) -> np.ndarray:
        """int64 array that survives upstream's pickle-broadcast to other ranks and tianshou Batch."""
        cfg = NO_VALUE if self.cfg_scale is None else round(self.cfg_scale * CFG_FIXED_POINT)
        vs = NO_VALUE if self.video_seed is None else self.video_seed
        as_ = NO_VALUE if self.action_seed is None else self.action_seed
        mw = NO_VALUE if self.mod_w is None else round(self.mod_w * CFG_FIXED_POINT)
        return np.array([vs, as_, cfg, int(self.clamp), self.clamp_key, self.snapshot_key, self.restore_key,
                         mw, int(self.mod_actions), int(self.sampler), self.n_steps, self.store_key,
                         self.inject_key], np.int64)

    @classmethod
    def decode(cls, arr: np.ndarray) -> ChunkControl:
        vals = [int(v) for v in np.asarray(arr).reshape(-1)[:13]]
        vs, as_, cfg, mode, key, snap, restore, mw, mact, smp, nst, store, inject = vals
        return cls(None if vs == NO_VALUE else vs, None if as_ == NO_VALUE else as_,
                   None if cfg == NO_VALUE else cfg / CFG_FIXED_POINT, ClampMode(mode), key, snap, restore,
                   None if mw == NO_VALUE else mw / CFG_FIXED_POINT, bool(mact), Sampler(smp), nst, store, inject)


# Action-head attributes that carry one session's history (see lazy_joint_video_action upstream)
HEAD_SESSION_STATE = ("kv_cache1", "kv_cache_neg", "crossattn_cache", "crossattn_cache_neg", "clip_feas", "ys",
                      "current_start_frame", "language", "skip_countdown")
# Rank-0 wrapper attributes that carry one session's history (ARDroidRoboarenaPolicy)
WRAPPER_SESSION_STATE = ("_frame_buffers", "_call_count", "_is_first_call", "_msg_index", "chunk_counter")
MAX_SNAPSHOTS = 3  # KV caches are GBs each; snapshots live in host RAM. The clamp arm keeps 2 chains


def _copy_tree(x, device: str | torch.device | None):
    """Deep copy of nested lists/tuples/dicts, moving tensors to device (None = keep their device)."""
    if torch.is_tensor(x):
        return x.detach().to(device, copy=True) if device is not None else x.detach().clone()
    if isinstance(x, dict):
        return {k: _copy_tree(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_copy_tree(v, device) for v in x)
    return x


def _tensor_device(x) -> torch.device | None:
    if torch.is_tensor(x):
        return x.device
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        for v in x:
            if (d := _tensor_device(v)) is not None:
                return d
    return None


@dataclasses.dataclass
class Args:
    model_path: str = "./checkpoints/DreamZero-DROID"
    port: int = 8000
    host: str = "127.0.0.1"  # localhost only: the server has no auth (Modal's tunnel passes 0.0.0.0)
    log_root: str = "./dz_logs"
    enable_dit_cache: bool = True  # False => all 16 steps run (needed for per-step probing)
    record_block_stride: int = 1  # record every k-th block
    record_branches: str = "cond"  # "cond" | "both" (both only meaningful with nproc=1)
    full_action_tokens: bool = False  # also store (24, D) action-token activations
    store_dtype: str = "float16"
    save_video_on_reset: bool = False  # upstream decodes + saves an mp4 on every reset
    timeout_seconds: int = 50000
    self_test: bool = False
    # Upstream's WANPolicyHead.__init__ loads the ~65 GB fp32 Wan2.1 base DiT, which the DreamZero
    # checkpoint then overwrites key-for-key. Skip reading those shards (verified bit-identical actions).
    skip_base_dit: bool = True
    # Run one seeded synthetic query before serving and compare it to STARTUP_REFERENCE.
    startup_check: bool = True
    # Upstream torch.compiles the text/image/VAE encoders and the scheduler. Compiled kernels pick
    # among variants by timing on first use, and the image encoder's variants differ in the last
    # bits, so outputs depended on which variant won on a given boot (actions sum 7.049 vs 6.843
    # for the same seeds). Eager mode is bit-reproducible across boots and as fast here (~1.7 s per
    # query on 2x H100), and skips the ~2 min compile. Keep False for research data.
    compile: bool = False


class SchedulerProxy:
    """Wraps upstream's FlowUniPCMultistepScheduler (one per denoising loop: video and action).
    Production: delegates. Euler: same sigma schedule, x <- x + (sigma_next - sigma) * v. Euler
    inverse: the schedule reversed (sigma 0 -> sigma_max), same update. The last step's output is
    handed to the instrumenter (the chunk's final latents, or the recovered noise when inverting)."""

    def __init__(self, inner, inst: "Instrumenter"):
        self._inner = inner
        self._inst = inst
        self._mode = inst.ctl.sampler

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_timesteps(self, num_inference_steps, device=None, **kw):
        self._inner.set_timesteps(num_inference_steps, device=device, **kw)
        if self._mode == Sampler.production:
            return
        sig = self._inner.sigmas.float()  # [sigma_max, ..., sigma_min, 0]
        if self._mode == Sampler.euler_inverse:
            sig = sig.flip(0)
        self.sigmas = sig
        self.timesteps = (sig[:-1] * self._inner.config.num_train_timesteps).to(torch.int64)

    def step(self, model_output, timestep, sample, step_index=None, return_dict=False, **kw):
        if self._mode == Sampler.production:
            out = self._inner.step(model_output=model_output, timestep=timestep, sample=sample,
                                   step_index=step_index, return_dict=False, **kw)[0]
        else:
            ds = self.sigmas[step_index + 1] - self.sigmas[step_index]
            out = (sample.float() + ds * model_output.float()).to(sample.dtype)
        if step_index == len(self.timesteps) - 1:
            # The scheduler sees video as (B, F, C, H, W) (the sampler transposes the generated
            # noise); store it in generate_noise's (B, C, F, H, W) so it can be injected as noise
            # and compared with the recorded noise_video directly.
            if out.dim() == 3:
                self._inst.final["action"] = out.detach().clone()
            else:
                self._inst.final["video"] = out.detach().transpose(1, 2).contiguous().clone()
        return (out,)


class Instrumenter:
    """Hooks into ``action_head`` (WANPolicyHead) of a loaded GrootSimPolicy."""

    def __init__(self, action_head, args: Args, rank: int, world_size: int):
        self.ah = action_head
        self.args = args
        self.rank = rank
        self.world_size = world_size
        self.blocks = list(action_head.model.blocks)
        self.record_ids = set(range(0, len(self.blocks), args.record_block_stride))
        self.dtype = getattr(torch, args.store_dtype)
        self._reset_chunk(None, None, False)
        self._orig_generate_noise = action_head.generate_noise
        self._orig_run = action_head._run_diffusion_steps
        action_head.generate_noise = self._generate_noise
        action_head._run_diffusion_steps = self._run_diffusion_steps
        # Guidance strength per query. Upstream asserts cfg_scale != 1 with 2 ranks (one branch per
        # GPU) and drops the negative branch at cfg 1 on 1 GPU (then crashes indexing it). We always
        # run both branches, so strength 1 = conditional-only video update on the same serving config.
        self.default_cfg = float(action_head.cfg_scale)
        action_head._prepare_text_inputs = self._prepare_text_inputs
        action_head._get_caches = self._get_caches
        # E4 third branch: its own KV / cross-attention caches (the history's keys and values depend
        # on the prompt), created alongside upstream's whenever an E4 session starts a sequence.
        self._orig_create_kv = action_head._create_kv_caches
        self._orig_create_ca = action_head._create_crossattn_caches
        action_head._create_kv_caches = self._create_kv_caches
        action_head._create_crossattn_caches = self._create_crossattn_caches
        self.mod_kv = None
        self.mod_ca = None
        self.in_mod_pass = False
        # clamp_key -> {video timestep -> noisy video latents fed to the DiT}; most recent kept
        self.clamp_store: collections.OrderedDict[int, dict[int, torch.Tensor]] = collections.OrderedDict()
        self.snapshots: collections.OrderedDict[int, dict[str, object]] = collections.OrderedDict()
        # E6: route upstream's scheduler construction through SchedulerProxy; final latents per tag
        self._ah_module = sys.modules[type(action_head).__module__]
        self._unipc_cls = self._ah_module.FlowUniPCMultistepScheduler
        self._ah_module.FlowUniPCMultistepScheduler = lambda *a, **kw: SchedulerProxy(self._unipc_cls(*a, **kw), self)
        self.latent_store: collections.OrderedDict[int, dict[str, torch.Tensor]] = collections.OrderedDict()
        self.blocks[0].register_forward_pre_hook(self._block0_pre)
        for i, b in enumerate(self.blocks):
            if i in self.record_ids:
                b.register_forward_hook(self._make_hook(i))

    # -- per-chunk state -----------------------------------------------------
    def _reset_chunk(self, video_seed, action_seed, record):
        self.video_seed, self.action_seed, self.record = video_seed, action_seed, record
        self.ctl = ChunkControl()
        self.action_preds: list[tuple[torch.Tensor, torch.Tensor]] = []  # (cond, negative) per DiT step
        self.clamp_misses = 0  # replay steps whose timestep the reference never computed (DiT cache)
        self.history_reset = False  # a restored session was reset by upstream (its prompt differed)
        self.noise_video_input = None  # ClampMode.noise: (video latents, timestep) of the first pass
        self.noise: dict[str, torch.Tensor] = {}
        self.split: tuple[int, int] | None = None  # (n_video, n_action)
        self.in_denoise = False
        self.step = -1
        self.branch = -1
        self.timesteps: list[float] = []
        self.acts: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
        self.layout: list[tuple[int, int, int, int]] = []  # (branch, step, block0 seq_len, split_ok)
        self.seq_lens: set[int] = set()
        self.mod_text: tuple[torch.Tensor, torch.Tensor] | None = None  # E4 prompt tokens (ids, mask)
        self.mod_emb: torch.Tensor | None = None  # E4 prompt embedding, encoded once per chunk
        self.action_preds_mod: list[torch.Tensor] = []  # E4 branch's action velocity per DiT step
        self.e4_ratio: list[float] = []  # |v_{l+mod} - v_l| / |v_l - v_neg| (video) per DiT step
        self.final: dict[str, torch.Tensor] = {}  # E6: last scheduler output per stream (video, action)

    def begin_chunk(self, video_seed=None, action_seed=None, record=True):
        self._reset_chunk(video_seed, action_seed, record)

    def wrap_policy(self, groot_policy) -> None:
        """Seeds ride inside the converted obs that upstream broadcasts to every
        rank, so all ranks (both CFG branches when nproc=2) draw the same noise."""
        orig = groot_policy.lazy_joint_forward_causal

        def wrapped(batch, *a, **kw):
            arr = None
            try:
                arr = batch.obs.__dict__.pop(CONTROL_KEY, None)  # tianshou Batch
            except AttributeError:
                if isinstance(batch.obs, dict):
                    arr = batch.obs.pop(CONTROL_KEY, None)
            if self.rank != 0:  # rank 0 already called begin_chunk with the record flag
                self._reset_chunk(None, None, False)
            mod_prompt = batch.obs.pop(MOD_PROMPT_KEY, "") if isinstance(batch.obs, dict) else \
                batch.obs.__dict__.pop(MOD_PROMPT_KEY, "")
            ctl = ChunkControl() if arr is None else ChunkControl.decode(arr)  # None: bypassed wrapper
            if isinstance(mod_prompt, np.ndarray):  # tianshou Batch stores strings as object arrays
                mod_prompt = mod_prompt.reshape(-1)[0] if mod_prompt.size else ""
            if ctl.mod_w is not None:
                self.mod_text = self._tokenize(groot_policy, batch.obs, str(mod_prompt))
            if ctl.clamp == ClampMode.replay and ctl.clamp_key not in self.clamp_store:
                raise ValueError("clamp=replay but no reference recorded under this clamp_tag on this boot")
            if ctl.restore_key and ctl.restore_key not in self.snapshots:
                raise ValueError("restore requested but no snapshot under this tag on this boot")
            if ctl.inject_key and ctl.inject_key not in self.latent_store:
                raise ValueError("inject requested but no latents stored under this tag on this boot")
            self.ctl = ctl
            self.video_seed, self.action_seed = ctl.video_seed, ctl.action_seed
            # every rank combines both branches' predictions itself, so every rank sets the strength
            self.ah.cfg_scale = self.default_cfg if ctl.cfg_scale is None else ctl.cfg_scale
            lang_in = None
            if ctl.restore_key:  # every rank holds its own caches, so every rank restores
                self.restore_head(ctl.restore_key)
                lang_in = self.ah.language
            saved = (self.ah.num_inference_steps, self.ah.dit_step_mask, self.ah.dynamic_cache_schedule)
            if ctl.sampler != Sampler.production:  # E6: every step runs the model, no velocity reuse
                n = ctl.n_steps or self.ah.num_inference_steps
                self.ah.num_inference_steps, self.ah.dit_step_mask = n, [True] * n
                self.ah.dynamic_cache_schedule = False
            try:
                out = orig(batch, *a, **kw)
            finally:
                self.ah.num_inference_steps, self.ah.dit_step_mask, self.ah.dynamic_cache_schedule = saved
            # Upstream drops the history (current_start_frame = 0, fresh caches) when the prompt differs
            # from the one the restored state was built with: the query then ignores the snapshot.
            if torch.is_tensor(lang_in) and torch.is_tensor(self.ah.language):
                self.history_reset = not (lang_in.shape == self.ah.language.shape
                                          and torch.equal(lang_in.to(self.ah.language.device), self.ah.language))
            if ctl.store_key:  # every rank ran the same loop, so every rank keeps its own copy
                self.latent_store[ctl.store_key] = dict(self.final)
                self.latent_store.move_to_end(ctl.store_key)
                while len(self.latent_store) > 64:  # ~0.5 MB each
                    self.latent_store.popitem(last=False)
            if ctl.snapshot_key:
                self.snapshot_head(ctl.snapshot_key)
            return out

        groot_policy.lazy_joint_forward_causal = wrapped

    @staticmethod
    def _tokenize(groot_policy, obs, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Prompt tokens exactly as upstream builds them (DROID's multi-view template, umt5), by
        running the policy's own eval transform on a copy of this query's obs with the prompt swapped."""
        from tianshou.data import Batch
        from groot.vla.model.n1_5.sim_policy import unsqueeze_dict_values

        obs = dict(obs.items()) if not isinstance(obs, dict) else dict(obs)
        obs = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
        obs["annotation.language.action_text"] = prompt
        if not groot_policy._check_state_is_batched(obs):
            obs = unsqueeze_dict_values(obs)
        norm = groot_policy.apply(Batch(obs=obs)).normalized_obs
        if isinstance(norm, Batch):
            norm = norm.__getstate__()
        return torch.as_tensor(norm["text"]).cuda(), torch.as_tensor(norm["text_attention_mask"]).cuda()

    def _create_kv_caches(self, batch_size, dtype, device, frame_seqlen):
        out = self._orig_create_kv(batch_size, dtype, device, frame_seqlen)
        self.mod_kv = self._orig_create_kv(batch_size, dtype, device, frame_seqlen)[0] \
            if self.ctl.mod_w is not None else None
        return out

    def _create_crossattn_caches(self, batch_size, dtype, device):
        out = self._orig_create_ca(batch_size, dtype, device)
        self.mod_ca = self._orig_create_ca(batch_size, dtype, device)[0] if self.ctl.mod_w is not None else None
        return out

    def _mod_pass(self, kw) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One DiT pass of the E4 branch (prompt + modifier) on its own caches, as upstream's
        _run_diffusion_steps runs each branch. Every rank runs it, so all ranks stay in step."""
        if self.mod_kv is None or self.mod_ca is None:
            raise ValueError("E4 must be on from a session's first chunk (its caches start with the sequence)")
        if self.mod_emb is None:
            self.mod_emb = self.ah.encode_prompt(*self.mod_text)
        meta = kw["kv_cache_metadata"]
        self.in_mod_pass = True
        try:
            obs_pred, act_pred, updated = self.ah.model(
                kw["noisy_input"], kw["timestep"], action=kw["action"], timestep_action=kw["timestep_action"],
                state=kw["state"], embodiment_id=kw["embodiment_id"], context=self.mod_emb,
                seq_len=kw["seq_len"], y=kw["y"], clip_feature=kw["clip_feature"], kv_cache=self.mod_kv,
                crossattn_cache=self.mod_ca, current_start_frame=meta["start_frame"])
        finally:
            self.in_mod_pass = False
        if meta["update_kv_cache"]:
            for i, u in enumerate(updated):
                self.mod_kv[i] = u.clone()
        return obs_pred.clone(), None if act_pred is None else act_pred.clone()

    def _apply_e4(self, out: list, mod_v: torch.Tensor, mod_a: torch.Tensor | None) -> list:
        """Rewrite the conditional prediction so upstream's combine, v_neg + s(v_cond' - v_neg),
        equals v_neg + s(v_l - v_neg) + w(v_{l+mod} - v_l): v_cond' = v_l + (w/s)(v_{l+mod} - v_l).
        Actions use the conditional prediction directly: a' = a_l + w(a_{l+mod} - a_l)."""
        w, s = float(self.ctl.mod_w), float(self.ah.cfg_scale)
        if s == 0:
            raise ValueError("E4 needs a nonzero guidance strength")
        (cv, ca), (nv, _) = out[0], out[1]
        d = mod_v.float() - cv.float()
        self.e4_ratio.append(float(d.norm() / ((cv.float() - nv.float()).norm() + 1e-8)))
        cv2 = (cv.float() + (w / s) * d).to(cv.dtype)
        ca2 = ca
        if self.ctl.mod_actions and mod_a is not None:
            ca2 = (ca.float() + w * (mod_a.float() - ca.float())).to(ca.dtype)
        if mod_a is not None:
            self.action_preds_mod.append(mod_a.detach().float())
        return [(cv2, ca2), *out[1:]]

    # -- session branching (UNTESTED on GPU) ---------------------------------
    def snapshot_head(self, key: int) -> None:
        self.snapshots[key] = {k: _copy_tree(getattr(self.ah, k), "cpu") for k in HEAD_SESSION_STATE}
        self.snapshots.move_to_end(key)
        while len(self.snapshots) > MAX_SNAPSHOTS:
            self.snapshots.popitem(last=False)

    def restore_head(self, key: int) -> None:
        device = next(self.ah.model.parameters()).device
        for k, v in self.snapshots[key].items():
            setattr(self.ah, k, _copy_tree(v, device if _tensor_device(v) is not None else None))
        self.mod_kv = self.mod_ca = None  # E4's branch history isn't snapshotted: E4 can't follow a restore

    # -- patches -------------------------------------------------------------
    def _generate_noise(self, shape, seed=None, device="cpu", dtype=torch.float16):
        is_action = len(shape) == 3  # (B, H, action_dim) vs (B, C, F, H, W)
        s = self.action_seed if is_action else self.video_seed
        s = seed if s is None else int(s)
        if self.ctl.inject_key:  # E6: start from saved latents (final latents to invert, or recovered noise)
            n = self.latent_store[self.ctl.inject_key]["action" if is_action else "video"]
            if tuple(n.shape) != tuple(shape):
                raise ValueError(f"injected latents {tuple(n.shape)} don't match the expected shape {tuple(shape)}")
            n = n.to(device=device, dtype=dtype).clone()
        else:
            g = None if s is None else torch.Generator(device).manual_seed(s)
            n = torch.randn(shape, generator=g, device=device, dtype=dtype)
        if is_action:
            self.noise["action"] = n
        else:
            self.noise["video"] = n
            _, _, f, h, w = shape
            self._n_video = f * (h // 2) * (w // 2)  # patch stride (1,2,2)
        if "video" in self.noise and "action" in self.noise:
            self.split = (self._n_video, self.noise["action"].shape[1])
        return n

    def _prepare_text_inputs(self, data) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Upstream's logic minus the cfg != 1 assert, always keeping the negative branch."""
        pos = (data["text"], data["text_attention_mask"])
        neg = (data["text_negative"], data["text_attention_mask_negative"])
        if self.ah.ip_size > 1:
            return [pos] if self.ah.ip_rank == 0 else [neg]
        return [pos, neg]

    def _get_caches(self, kv_caches_input: list) -> list:
        """Upstream's cache selection minus the cfg != 1 assert, always keeping the negative cache."""
        if self.ah.ip_size > 1:
            return [kv_caches_input[0]] if self.ah.ip_rank == 0 else [kv_caches_input[1]]
        return list(kv_caches_input[:2])

    def _run_diffusion_steps(self, **kw):  # upstream always calls it with keyword arguments
        self.step += 1
        self.branch = -1
        t = kw["timestep"]
        self.timesteps.append(float(t.flatten()[0]))
        denoising = kw["action"] is not None  # vs. the KV-cache refresh passes over clean frames
        if denoising and self.ctl.clamp == ClampMode.noise:
            if self.noise_video_input is None:
                self.noise_video_input = (kw["noisy_input"].detach().clone(), t.detach().clone())
            else:
                kw["noisy_input"], kw["timestep"] = (x.clone() for x in self.noise_video_input)  # copies: the store stays pristine
        elif denoising and self.ctl.clamp != ClampMode.none:
            tkey = int(t.flatten()[0])
            if self.ctl.clamp == ClampMode.record:
                ref = self.clamp_store.setdefault(self.ctl.clamp_key, {})
                ref[tkey] = kw["noisy_input"].detach().clone()
                self.clamp_store.move_to_end(self.ctl.clamp_key)
                while len(self.clamp_store) > 256:  # ~2 MB of GPU memory per reference
                    self.clamp_store.popitem(last=False)
            elif (ref_latents := self.clamp_store[self.ctl.clamp_key].get(tkey)) is None:
                self.clamp_misses += 1  # reference skipped this step (DiT cache): use own latents
            else:
                kw["noisy_input"] = ref_latents.clone()  # a copy, so a reference can be replayed again
        self.in_denoise = True
        try:
            out = self._orig_run(**kw)
            mod = self._mod_pass(kw) if self.ctl.mod_w is not None else None
        finally:
            self.in_denoise = False
        if denoising:  # after the rank exchange: out[0] = conditional, out[1] = negative branch
            self.action_preds.append((out[0][1].detach().float(), out[1][1].detach().float()))
            if mod is not None:
                out = self._apply_e4(list(out), *mod)
        return out

    def _block0_pre(self, module, args):
        if self.in_denoise and not self.in_mod_pass:
            self.branch += 1  # each model call inside a step = one CFG branch (0=cond)

    def _branch_label(self) -> int:
        return self.rank if self.world_size > 1 else self.branch

    def _make_hook(self, block_idx: int):
        def hook(module, inputs, output):
            if not (self.record and self.in_denoise and self.split is not None) or self.in_mod_pass:
                return  # the E4 branch isn't recorded: activations stay the conditional branch's
            br = self._branch_label()
            if self.args.record_branches == "cond" and br != 0:
                return
            x = output[0] if isinstance(output, (tuple, list)) else output
            x = x.detach()
            S = x.shape[1]
            self.seq_lens.add(S)
            nv, na = self.split
            if block_idx == min(self.record_ids):
                self.layout.append((br, self.step, S, int(nv + na <= S)))
            rec = {}
            if nv + na <= S:
                rec["video_mean"] = x[:, :nv].mean(1)
                rec["action_mean"] = x[:, nv:nv + na].mean(1)
                if S > nv + na:
                    rec["state_mean"] = x[:, nv + na:].mean(1)
                if self.args.full_action_tokens:
                    rec["action_tokens"] = x[:, nv:nv + na]
            else:  # unexpected layout: keep something, flag via seq_lens
                rec["all_mean"] = x.mean(1)
            self.acts[(br, self.step, block_idx)] = {k: v.to(self.dtype) for k, v in rec.items()}
        return hook

    # -- export --------------------------------------------------------------
    def export(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "timesteps": np.array(self.timesteps, np.float32),
            "split_video_action": np.array(self.split or (-1, -1)),  # (-1, -1): noise never drawn
            "seq_lens": np.array(sorted(self.seq_lens)),
        }
        enc = self.ctl.encode()
        out["video_seed"], out["action_seed"] = enc[0], enc[1]
        out["cfg_scale"] = np.float32(self.ah.cfg_scale)
        out["clamp_mode"] = np.int64(self.ctl.clamp)
        out["clamp_misses"] = np.int64(self.clamp_misses)
        out["history_reset"] = np.int64(self.history_reset)
        out["mod_w"] = np.float32(np.nan if self.ctl.mod_w is None else self.ctl.mod_w)
        out["mod_actions"] = np.int64(self.ctl.mod_actions)
        out["sampler"] = np.int64(self.ctl.sampler)
        out["n_steps"] = np.int64(self.ctl.n_steps)
        if self.ctl.sampler != Sampler.production or self.ctl.store_key or self.ctl.inject_key:
            for k, v in self.final.items():  # E6 queries only: final latents (or recovered noise)
                out[f"final_{k}"] = v.float().cpu().numpy()
        if self.e4_ratio:
            out["e4_mod_text_ratio"] = np.array(self.e4_ratio, np.float32)
        if self.action_preds_mod:
            out["action_pred_mod"] = torch.stack(self.action_preds_mod).squeeze(1).cpu().numpy()
        if self.action_preds:  # (DiT steps, 24, 32): actions use cond only; negative is discarded upstream
            out["action_pred_cond"] = torch.stack([c for c, _ in self.action_preds]).squeeze(1).cpu().numpy()
            out["action_pred_neg"] = torch.stack([n for _, n in self.action_preds]).squeeze(1).cpu().numpy()
        for k, v in self.noise.items():
            out[f"noise_{k}"] = v.float().cpu().numpy()
        out["layout"] = np.array(self.layout, np.int64).reshape(-1, 4)  # (branch, step, seq_len, split_ok)
        if self.acts:
            keys = sorted(self.acts)
            names = sorted({n for k in keys for n in self.acts[k]})
            for name in names:
                ks = [k for k in keys if name in self.acts[k]]
                # rows of act_<name>_index: (branch, step, block)
                out[f"act_{name}_index"] = np.array(ks, np.int32)
                out[f"act_{name}"] = torch.stack([self.acts[k][name] for k in ks]).float().cpu().numpy().astype(
                    np.float16 if self.dtype == torch.float16 else np.float32)
        return out


def action_gap(rec: dict[str, np.ndarray]) -> float | None:
    """E2 summary: mean over DiT steps of |v_cond - v_neg| / |v_cond| on the 8 used action dims.
    0 = the prompt doesn't change the action velocity; None when no denoising step ran."""
    if "action_pred_cond" not in rec:
        return None
    c, n = rec["action_pred_cond"][..., :8], rec["action_pred_neg"][..., :8]
    num = np.linalg.norm((c - n).reshape(len(c), -1), axis=1)
    den = np.linalg.norm(c.reshape(len(c), -1), axis=1) + 1e-8
    return float(np.mean(num / den))


class InstrumentedPolicy(ARDroidRoboarenaPolicy):
    def __init__(self, groot_policy, signal_group, output_dir, inst: Instrumenter, args: Args,
                 serving: dict[str, object]):
        super().__init__(groot_policy=groot_policy, signal_group=signal_group, output_dir=output_dir)
        self.inst = inst
        self.args = args
        self.serving = serving  # echoed in every reply so each record carries its serving config
        self.log_root = Path(args.log_root)
        self.pool = cf.ThreadPoolExecutor(max_workers=2)
        self.chunk_counter = 0
        self._pending_control = ChunkControl().encode()
        self._pending_mod_prompt = ""
        self.wrapper_snapshots: collections.OrderedDict[int, dict[str, object]] = collections.OrderedDict()

    def _convert_observation(self, obs: dict) -> dict:
        conv = super()._convert_observation(obs)
        conv[CONTROL_KEY] = self._pending_control
        conv[MOD_PROMPT_KEY] = self._pending_mod_prompt
        return conv

    def _reset_state(self, save_video: bool = True) -> None:
        super()._reset_state(save_video=save_video and self.args.save_video_on_reset)
        self.video_across_time = []
        self.chunk_counter = 0

    def infer(self, obs: dict):
        # Stock clients send no dz_control: then every field falls back to upstream behaviour.
        ctl = obs.pop("dz_control", {})
        sid = obs["session_id"]  # the server metadata declares needs_session_id=True
        control = ChunkControl.from_request(ctl)
        self._pending_control = control.encode()
        self._pending_mod_prompt = str(ctl.get("mod_prompt") or "")
        # Refuse a bad control here, before super().infer broadcasts it: a raise inside the forward
        # happens on every rank and the non-zero ranks' worker loop exits for good.
        inst = self.inst
        if control.clamp == ClampMode.replay and control.clamp_key not in inst.clamp_store:
            raise ValueError("clamp=replay but no reference recorded under this clamp_tag on this boot")
        if control.restore_key and (control.restore_key not in self.wrapper_snapshots
                                    or control.restore_key not in inst.snapshots):
            raise ValueError("restore requested but no snapshot under this tag on this boot")
        if control.inject_key and control.inject_key not in inst.latent_store:
            raise ValueError("inject requested but no latents stored under this tag on this boot")
        if control.mod_w is not None:
            s = inst.default_cfg if control.cfg_scale is None else control.cfg_scale
            if not s:
                raise ValueError("E4 needs a nonzero guidance strength")
            if control.restore_key:
                raise ValueError("E4 can't follow a restore (its branch history isn't snapshotted)")
        self.inst.begin_chunk(None, None, bool(ctl.get("record", True)))
        if control.restore_key:  # continue the snapshotted history under this (new) session id
            for k, v in self.wrapper_snapshots[control.restore_key].items():
                setattr(self, k, copy.deepcopy(v))
            self._current_session_id = sid  # so super().infer doesn't treat it as a new session
        t0 = time.perf_counter()
        action = super().infer(obs)  # handles session change / reset; includes rank broadcast
        t1 = time.perf_counter()
        if control.snapshot_key:
            self.wrapper_snapshots[control.snapshot_key] = {
                k: copy.deepcopy(getattr(self, k)) for k in WRAPPER_SESSION_STATE}
            self.wrapper_snapshots.move_to_end(control.snapshot_key)
            while len(self.wrapper_snapshots) > MAX_SNAPSHOTS:
                self.wrapper_snapshots.popitem(last=False)
        k = ctl.get("chunk_index", self.chunk_counter)
        self.chunk_counter += 1
        rec = self.inst.export()
        vp = self.video_across_time[-1] if self.video_across_time else None
        if torch.is_tensor(vp):
            rec["video_pred_latents"] = vp.float().cpu().numpy()
        rec["action_chunk"] = np.asarray(action)
        path = self.log_root / str(sid) / f"chunk_{int(k):04d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pool.submit(np.savez, path, **rec)
        # keep memory bounded: upstream accumulates every predicted chunk for a video
        if len(self.video_across_time) > 64:
            self.video_across_time = self.video_across_time[-8:]
        t2 = time.perf_counter()
        return {
            "actions": action,
            "debug": {
                "record_path": str(path), "chunk_index": int(k), "server_latency_s": t1 - t0,
                # model_s: DreamZero forward incl. CFG exchange; export_s: pulling records to CPU
                # (the .npz write itself runs in a background thread)
                "timing": {"model_s": t1 - t0, "export_s": t2 - t1, "total_s": t2 - t0},
                "serving": self.serving,
                "dit_steps_run": len(rec["timesteps"]), "seq_lens": rec["seq_lens"].tolist(),
                "layout": rec["layout"].tolist(),
                "split_video_action": rec["split_video_action"].tolist(),
                "video_seed": int(rec["video_seed"]), "action_seed": int(rec["action_seed"]),
                "cfg_scale": float(rec["cfg_scale"]), "clamp": ClampMode(int(rec["clamp_mode"])).name,
                "clamp_misses": int(rec["clamp_misses"]), "history_reset": bool(rec["history_reset"]),
                "mod_w": None if control.mod_w is None else control.mod_w,
                "mod_actions": control.mod_actions,
                # |v_{l+mod} - v_l| / |v_l - v_neg|; the push applied relative to the guidance term is (w/s) times this
                "e4_mod_text_ratio": float(np.mean(rec["e4_mod_text_ratio"])) if "e4_mod_text_ratio" in rec else None,
                "e4_push_ratio": (float(np.mean(rec["e4_mod_text_ratio"])) * control.mod_w / float(rec["cfg_scale"])
                                  if "e4_mod_text_ratio" in rec and float(rec["cfg_scale"]) else None),
                "action_cond_neg_gap": action_gap(rec),
            },
        }


def _synthetic_obs() -> dict:
    rng = np.random.default_rng(0)
    img = lambda: rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)  # noqa: E731
    return {
        "observation/exterior_image_0_left": img(), "observation/exterior_image_1_left": img(),
        "observation/wrist_image_left": img(), "observation/joint_position": np.zeros(7),
        "observation/cartesian_position": np.zeros(6), "observation/gripper_position": np.zeros(1),
        "prompt": "put the cube in the bowl",
    }


# Expected startup-check result per serving config (seeds 1, 2 on _synthetic_obs). Key:
# (gpu, world_size, attention_backend, dit_cache, compile). Value: actions_hash (see below).
STARTUP_REFERENCE: dict[tuple[str, int, str, bool, bool], str] = {
    ("NVIDIA H100 80GB HBM3", 2, "torch", True, False): "bc96ee390b9f",  # 2 diag boots, 2026-12-21
    # 1 rank (serve_1gpu) gave the same hash on 2026-12-22: identical to 2-rank serving on this check
    ("NVIDIA H100 80GB HBM3", 1, "torch", True, False): "bc96ee390b9f",
    # Kempner kempner_rtx (torch 2.8.0+cu129): 2 boots agreed, 2026-12-22 (jobs 4530482, 4531872)
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 2, "torch", True, False): "6792cf052dff",
}


def actions_hash(a: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(a, np.float64).tobytes()).hexdigest()[:12]


def startup_check(policy: InstrumentedPolicy) -> None:
    """One seeded synthetic query; logs MATCH/MISMATCH against STARTUP_REFERENCE for this config.
    A MISMATCH means this boot's numerics differ from the reference: don't mix its data with others."""
    t0 = time.perf_counter()
    r = policy.infer({**_synthetic_obs(), "session_id": "startup-check",
                      "dz_control": {"video_seed": 1, "action_seed": 2, "chunk_index": 0, "record": False}})
    a = np.asarray(r["actions"])
    s = policy.serving
    key = (s["gpu"], s["world_size"], s["attention_backend"], s["dit_cache"], s["compile"])
    got, want = actions_hash(a), STARTUP_REFERENCE.get(key)
    verdict = "NO REFERENCE for this config" if want is None else ("MATCH" if got == want else "MISMATCH")
    log.info("STARTUP CHECK %s actions_hash=%s (reference %s) sum=%.7f (%.1fs)", verdict, got, want,
             float(a.sum()), time.perf_counter() - t0)


def self_test(policy: InstrumentedPolicy) -> None:
    """Determinism + hook sanity on a synthetic observation."""
    base = _synthetic_obs()
    outs = []
    for i, (vs, as_) in enumerate([(1, 2), (1, 2), (3, 4)]):
        r = policy.infer({**base, "session_id": f"selftest-{i}",
                          "dz_control": {"video_seed": vs, "action_seed": as_, "chunk_index": 0}})
        outs.append(np.asarray(r["actions"]))
        log.info("self-test %d: debug=%s", i, r["debug"])
    policy.pool.shutdown(wait=True)
    log.info("same seed  max|da| = %.3g (expect ~0; nonzero => kernel nondeterminism)",
             np.abs(outs[0] - outs[1]).max())
    log.info("diff seed  max|da| = %.3g (expect > 0)", np.abs(outs[0] - outs[2]).max())


def main(args: Args) -> None:
    os.environ["ENABLE_DIT_CACHE"] = "true" if args.enable_dit_cache else "false"
    os.environ.setdefault("ATTENTION_BACKEND", "TE")
    torch._dynamo.config.recompile_limit = 800
    if not args.compile:
        torch._dynamo.config.disable = True  # upstream's torch.compile wrappers become no-ops

    mesh = init_mesh()
    rank, world = dist.get_rank(), dist.get_world_size()
    signal_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=args.timeout_seconds))
    if args.skip_base_dit:
        import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as ahm
        _orig_load_file = ahm.load_file

        def _load_file(path, *a, **kw):
            if "Wan2.1-I2V-14B-480P" in str(path) and "diffusion_pytorch_model" in str(path):
                log.info("skipping base DiT shard %s (overwritten by DreamZero checkpoint)", Path(path).name)
                return {}
            return _orig_load_file(path, *a, **kw)

        ahm.load_file = _load_file
    # Load one rank at a time: loading peaks at ~137 GiB host RAM per rank, so concurrent loads
    # would need ~2x the container memory. Construction has no collectives, so this is safe.
    for r in range(world):
        if rank == r:
            policy = GrootSimPolicy(embodiment_tag=EmbodimentTag("oxe_droid"), model_path=args.model_path,
                                    device="cuda", device_mesh=mesh)
            gc.collect()
        dist.barrier(group=signal_group)
    ah = policy.trained_model.action_head
    log.info("rank %d/%d: %d DiT blocks, cfg_scale=%s, steps=%s, default seed=%s",
             rank, world, len(ah.model.blocks), ah.cfg_scale, ah.num_inference_steps, ah.seed)

    # every rank patches noise (all ranks must draw the same noise); rank 0 records
    inst = Instrumenter(ah, args, rank, world)
    inst.wrap_policy(policy)

    if rank == 0:
        Path(args.log_root).mkdir(parents=True, exist_ok=True)
        serving = {"gpu": torch.cuda.get_device_name(0), "world_size": world,
                   "attention_backend": os.environ["ATTENTION_BACKEND"], "dit_cache": args.enable_dit_cache,
                   "compile": args.compile, "torch": torch.__version__}
        log.info("serving config: %s", serving)
        wrapper = InstrumentedPolicy(policy, signal_group, os.path.join(args.log_root, "_videos"), inst, args,
                                     serving)
        if args.self_test:
            self_test(wrapper)
            return
        if args.startup_check:
            startup_check(wrapper)
        cfg = PolicyServerConfig(image_resolution=(180, 320), needs_wrist_camera=True, n_external_cameras=2,
                                 needs_stereo_camera=False, needs_session_id=True, action_space="joint_position")
        RoboarenaServer(policy=wrapper, server_config=cfg, host=args.host, port=args.port).serve_forever()
    else:
        # Non-zero ranks follow rank 0's broadcasts; seeds arrive inside the converted obs.
        server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port,
                                       metadata={}, output_dir=None, signal_group=signal_group)
        import asyncio
        asyncio.run(server._worker_loop())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
