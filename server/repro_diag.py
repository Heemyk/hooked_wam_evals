"""Cross-boot reproducibility diagnostic for DreamZero (run with torchrun, same layout as the server).

Hypothesis: torch.compile'd parts of upstream (text encoder, image encoder, VAE encode, scheduler,
small DiT helpers) autotune Triton kernel variants by timing on first use. Variants reduce in
different orders, so results differ in the last bits; the choice is made once per process (cache
lives in the container's ephemeral /tmp), giving "bit-identical within a boot, different across
boots". The 8 CFG denoising steps and DiT-cache thresholds then amplify the difference.

One boot runs these phases on the same synthetic obs and seeds (1, 2), each in a fresh session:
  compiled_a / compiled_b    as served: repeatability within one process
  recompile_1 / recompile_2  torch._dynamo.reset() first, so every compiled fn recompiles and
                             re-autotunes (inductor caches disabled via env): if hashes change
                             here, autotuning is the mechanism
  eager_a / eager_b          dynamo disabled: the candidate fix
Every phase hashes: text-encoder output, image-encoder output, VAE-encode output, the first DiT
output, and the returned actions, on both ranks. Weight fingerprints are logged once per rank.
Lines start with "DIAG" (and are also written as JSON to <out_dir>) for comparing boots.

Phase commands reach rank 1 the same way the noise seeds do: inside the converted observation that
rank 0 broadcasts, popped by a wrapper on ``lazy_joint_forward_causal`` on every rank.
"""

from __future__ import annotations

import dataclasses
import datetime
import gc
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import tyro

# The server module puts the DreamZero repo on sys.path and imports upstream's pieces.
import dreamzero_instrumented as dzi

log = logging.getLogger("repro_diag")
DIAG_KEY = "dz_diag"
CMD_NONE, CMD_RECOMPILE, CMD_EAGER, CMD_EXIT = 0, 1, 2, 9
PHASES = [("compiled_a", CMD_NONE), ("compiled_b", CMD_NONE), ("recompile_1", CMD_RECOMPILE),
          ("recompile_2", CMD_RECOMPILE), ("eager_a", CMD_EAGER), ("eager_b", CMD_NONE)]


@dataclasses.dataclass
class DiagArgs:
    model_path: str = "./checkpoints/DreamZero-DROID"
    out_dir: str = "./dz_diag"
    boot_label: str = "boot"
    timeout_seconds: int = 50000


def tensor_hash(x: torch.Tensor) -> str:
    """Bit-exact hash of a tensor's values (dtype preserved)."""
    t = x.detach().contiguous().cpu()
    raw = t.view(torch.int16) if t.dtype == torch.bfloat16 else t  # numpy has no bf16
    return hashlib.sha1(raw.numpy().tobytes()).hexdigest()[:12]


def first_tensor(out: object) -> torch.Tensor | None:
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        for o in out:
            if (t := first_tensor(o)) is not None:
                return t
    if isinstance(out, dict):
        for o in out.values():
            if (t := first_tensor(o)) is not None:
                return t
    return None


def weight_fingerprint(module: torch.nn.Module) -> dict[str, float]:
    """Order-independent, value-sensitive fingerprint computed on GPU (no 28 GB host copy)."""
    s1 = torch.zeros((), dtype=torch.float64, device="cuda")
    s2 = torch.zeros((), dtype=torch.float64, device="cuda")
    n = 0
    for p in module.parameters():
        d = p.detach().to("cuda", torch.float64)
        s1 += d.sum()
        s2 += (d * d).sum()
        n += p.numel()
    for b in module.buffers():
        if b.is_floating_point():
            s1 += b.detach().to("cuda", torch.float64).sum()
    return {"sum": float(s1), "sumsq": float(s2), "numel": n}


class Recorder:
    """Hashes outputs of the stages we care about, per phase."""

    def __init__(self, ah, rank: int) -> None:
        self.rank = rank
        self.phase = "load"
        self.records: dict[str, dict[str, list[str]]] = {}
        ah.text_encoder.register_forward_hook(self._hook("text_encoder"))
        ah.image_encoder.model.visual.register_forward_hook(self._hook("image_encoder"))
        ah.model.register_forward_hook(self._hook("dit"))
        orig_encode = ah.vae.model.encode  # already the compiled callable

        def encode(*a, **kw):
            out = orig_encode(*a, **kw)
            self._add("vae_encode", first_tensor(out))
            return out

        ah.vae.model.encode = encode

    def _add(self, name: str, t: torch.Tensor | None) -> None:
        if t is not None:
            self.records.setdefault(self.phase, {}).setdefault(name, []).append(tensor_hash(t))

    def _hook(self, name: str):
        def hook(module, inputs, output):
            self._add(name, first_tensor(output))
        return hook


def apply_command(cmd: int, rank: int) -> None:
    if cmd == CMD_EXIT:
        log.info("DIAG rank %d exiting", rank)
        logging.shutdown()
        os._exit(0)  # rank 1 sits in upstream's worker loop forever; leave both ranks together
    if cmd in (CMD_RECOMPILE, CMD_EAGER):
        if cmd == CMD_EAGER:
            torch._dynamo.config.disable = True
        torch._dynamo.reset()
        torch.cuda.synchronize()
        log.info("DIAG rank %d applied command %d (dynamo disabled=%s)", rank, cmd,
                 torch._dynamo.config.disable)


class DiagPolicy(dzi.InstrumentedPolicy):
    """Adds the phase command to the observation rank 0 broadcasts."""

    command = CMD_NONE

    def _convert_observation(self, obs: dict) -> dict:
        conv = super()._convert_observation(obs)
        conv[DIAG_KEY] = np.array([self.command], np.int64)
        return conv


def wrap_for_commands(groot_policy, rank: int, recorder: Recorder) -> None:
    inner = groot_policy.lazy_joint_forward_causal  # already wrapped by Instrumenter (seeds)

    def wrapped(batch, *a, **kw):
        cmd = int(np.asarray(batch.obs.__dict__.pop(DIAG_KEY, [CMD_NONE])).reshape(-1)[0])
        apply_command(cmd, rank)
        return inner(batch, *a, **kw)

    groot_policy.lazy_joint_forward_causal = wrapped


def main(args: DiagArgs) -> None:
    os.environ.setdefault("ATTENTION_BACKEND", "TE")
    os.environ["ENABLE_DIT_CACHE"] = "true"
    torch._dynamo.config.recompile_limit = 800
    mesh = dzi.init_mesh()
    rank, world = dist.get_rank(), dist.get_world_size()
    signal_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=args.timeout_seconds))

    import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as ahm  # same skip as server
    orig_load_file = ahm.load_file

    def load_file(path, *a, **kw):
        if "Wan2.1-I2V-14B-480P" in str(path) and "diffusion_pytorch_model" in str(path):
            return {}
        return orig_load_file(path, *a, **kw)

    ahm.load_file = load_file
    for r in range(world):  # sequential load, as in the server
        if rank == r:
            policy = dzi.GrootSimPolicy(embodiment_tag=dzi.EmbodimentTag("oxe_droid"),
                                        model_path=args.model_path, device="cuda", device_mesh=mesh)
            gc.collect()
        dist.barrier(group=signal_group)

    ah = policy.trained_model.action_head
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {name: weight_fingerprint(m) for name, m in
               [("dit", ah.model), ("text_encoder", ah.text_encoder),
                ("image_encoder", ah.image_encoder.model), ("vae", ah.vae.model)]}
    log.info("DIAG rank %d weights %s", rank, json.dumps(weights))

    server_args = dzi.Args(model_path=args.model_path, log_root=str(out_dir / "records"))
    inst = dzi.Instrumenter(ah, server_args, rank, world)
    inst.wrap_policy(policy)
    recorder = Recorder(ah, rank)
    wrap_for_commands(policy, rank, recorder)

    def dump() -> None:
        (out_dir / f"{args.boot_label}_rank{rank}.json").write_text(
            json.dumps({"weights": weights, "stages": recorder.records}, indent=1))

    if rank != 0:
        # Rank 1 gets one forward call per rank-0 query, in PHASES order: label calls by sequence.
        phase_iter = iter(PHASES)
        with_commands = policy.lazy_joint_forward_causal

        def labelled(batch, *a, **kw):
            recorder.phase = next(phase_iter, ("extra", CMD_NONE))[0]
            try:
                return with_commands(batch, *a, **kw)
            finally:
                dump()

        policy.lazy_joint_forward_causal = labelled
        server = dzi.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=8000, metadata={},
                                           output_dir=None, signal_group=signal_group)
        import asyncio
        asyncio.run(server._worker_loop())
        return

    serving = {"gpu": torch.cuda.get_device_name(0), "world_size": world,
               "attention_backend": os.environ["ATTENTION_BACKEND"], "torch": torch.__version__}
    wrapper = DiagPolicy(policy, signal_group, str(out_dir / "_videos"), inst, server_args, serving)
    base = dzi._synthetic_obs()
    results = {}
    for i, (name, cmd) in enumerate(PHASES):
        recorder.phase = name
        wrapper.command = cmd
        t0 = time.perf_counter()
        r = wrapper.infer({**base, "session_id": f"diag-{name}",
                           "dz_control": {"video_seed": 1, "action_seed": 2, "chunk_index": 0, "record": False}})
        wrapper.command = CMD_NONE
        a = np.asarray(r["actions"])
        results[name] = {"actions_hash": hashlib.sha1(a.astype(np.float64).tobytes()).hexdigest()[:12],
                         "actions_sum": float(a.sum()), "seconds": time.perf_counter() - t0,
                         "dynamo_disabled": bool(torch._dynamo.config.disable),
                         # compiled graphs created so far: must not grow during eager phases
                         "unique_graphs": int(torch._dynamo.utils.counters["stats"]["unique_graphs"])}
        log.info("DIAG phase %s actions %s stages %s", name, json.dumps(results[name]),
                 json.dumps(recorder.records.get(name, {})))
        (out_dir / f"{args.boot_label}_rank0.json").write_text(
            json.dumps({"weights": weights, "serving": serving, "results": results,
                        "stages": recorder.records}, indent=1))
    wrapper.pool.shutdown(wait=True)
    log.info("DIAG done")
    wrapper.command = CMD_EXIT
    wrapper.infer({**base, "session_id": "diag-exit", "dz_control": {"record": False}})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(DiagArgs))
