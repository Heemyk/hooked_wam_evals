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
import dataclasses
import datetime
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
SEED_KEY = "dz_seeds"
NO_SEED = -1  # encodes "client sent no seed" in int arrays (rank broadcast, .npz), which can't hold None


@dataclasses.dataclass(frozen=True)
class NoiseSeeds:
    """Per-chunk noise seeds. None = the client didn't set one, so upstream's default (1140) applies."""

    video: int | None = None
    action: int | None = None

    def encode(self) -> np.ndarray:
        """int64 array that survives upstream's pickle-broadcast to other ranks and tianshou Batch."""
        return np.array([NO_SEED if s is None else s for s in (self.video, self.action)], np.int64)

    @classmethod
    def decode(cls, arr: np.ndarray) -> NoiseSeeds:
        vs, as_ = (int(v) for v in np.asarray(arr).reshape(-1)[:2])
        return cls(None if vs == NO_SEED else vs, None if as_ == NO_SEED else as_)


@dataclasses.dataclass
class Args:
    model_path: str = "./checkpoints/DreamZero-DROID"
    port: int = 8000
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
        self.blocks[0].register_forward_pre_hook(self._block0_pre)
        for i, b in enumerate(self.blocks):
            if i in self.record_ids:
                b.register_forward_hook(self._make_hook(i))

    # -- per-chunk state -----------------------------------------------------
    def _reset_chunk(self, video_seed, action_seed, record):
        self.video_seed, self.action_seed, self.record = video_seed, action_seed, record
        self.noise: dict[str, torch.Tensor] = {}
        self.split: tuple[int, int] | None = None  # (n_video, n_action)
        self.in_denoise = False
        self.step = -1
        self.branch = -1
        self.timesteps: list[float] = []
        self.acts: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
        self.layout: list[tuple[int, int, int, int]] = []  # (branch, step, block0 seq_len, split_ok)
        self.seq_lens: set[int] = set()

    def begin_chunk(self, video_seed=None, action_seed=None, record=True):
        self._reset_chunk(video_seed, action_seed, record)

    def wrap_policy(self, groot_policy) -> None:
        """Seeds ride inside the converted obs that upstream broadcasts to every
        rank, so all ranks (both CFG branches when nproc=2) draw the same noise."""
        orig = groot_policy.lazy_joint_forward_causal

        def wrapped(batch, *a, **kw):
            seeds = None
            try:
                seeds = batch.obs.__dict__.pop(SEED_KEY, None)  # tianshou Batch
            except AttributeError:
                if isinstance(batch.obs, dict):
                    seeds = batch.obs.pop(SEED_KEY, None)
            if self.rank != 0:  # rank 0 already called begin_chunk with the record flag
                self._reset_chunk(None, None, False)
            if seeds is not None:  # None only for callers that bypass InstrumentedPolicy
                decoded = NoiseSeeds.decode(seeds)
                self.video_seed, self.action_seed = decoded.video, decoded.action
            return orig(batch, *a, **kw)

        groot_policy.lazy_joint_forward_causal = wrapped

    # -- patches -------------------------------------------------------------
    def _generate_noise(self, shape, seed=None, device="cpu", dtype=torch.float16):
        is_action = len(shape) == 3  # (B, H, action_dim) vs (B, C, F, H, W)
        s = self.action_seed if is_action else self.video_seed
        s = seed if s is None else int(s)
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

    def _run_diffusion_steps(self, *a, **kw):
        self.step += 1
        self.branch = -1
        t = kw.get("timestep", a[1] if len(a) > 1 else None)
        self.timesteps.append(float(t.flatten()[0]) if torch.is_tensor(t) else float("nan"))
        self.in_denoise = True
        try:
            return self._orig_run(*a, **kw)
        finally:
            self.in_denoise = False

    def _block0_pre(self, module, args):
        if self.in_denoise:
            self.branch += 1  # each model call inside a step = one CFG branch (0=cond)

    def _branch_label(self) -> int:
        return self.rank if self.world_size > 1 else self.branch

    def _make_hook(self, block_idx: int):
        def hook(module, inputs, output):
            if not (self.record and self.in_denoise and self.split is not None):
                return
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
        out["video_seed"], out["action_seed"] = NoiseSeeds(self.video_seed, self.action_seed).encode()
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
        self._pending_seeds = NoiseSeeds().encode()

    def _convert_observation(self, obs: dict) -> dict:
        conv = super()._convert_observation(obs)
        conv[SEED_KEY] = self._pending_seeds
        return conv

    def _reset_state(self, save_video: bool = True) -> None:
        super()._reset_state(save_video=save_video and self.args.save_video_on_reset)
        self.video_across_time = []
        self.chunk_counter = 0

    def infer(self, obs: dict):
        # Stock clients send no dz_control: then every field falls back to upstream behaviour.
        ctl = obs.pop("dz_control", {})
        sid = obs["session_id"]  # the server metadata declares needs_session_id=True
        self._pending_seeds = NoiseSeeds(ctl.get("video_seed"), ctl.get("action_seed")).encode()
        self.inst.begin_chunk(None, None, bool(ctl.get("record", True)))
        t0 = time.perf_counter()
        action = super().infer(obs)  # handles session change / reset; includes rank broadcast
        t1 = time.perf_counter()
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
        RoboarenaServer(policy=wrapper, server_config=cfg, host="0.0.0.0", port=args.port).serve_forever()
    else:
        # Non-zero ranks follow rank 0's broadcasts; seeds arrive inside the converted obs.
        server = WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port,
                                       metadata={}, output_dir=None, signal_group=signal_group)
        import asyncio
        asyncio.run(server._worker_loop())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
