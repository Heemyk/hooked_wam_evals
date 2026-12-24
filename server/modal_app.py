"""DreamZero-DROID on Modal: checkpoint download (CPU) + instrumented self-test (GPU).

  modal run server/modal_app.py::download      # once, CPU only, fills the volume
  modal run server/modal_app.py::selftest      # GPU, loads model, runs 3 seeded queries
  modal run --detach server/modal_app.py::serve   # GPU server behind a TCP tunnel (prints POLICY_TUNNEL)

Costs (Modal, Dec 2026): A100-80GB $2.69/h, H100 $4.29/h, memory $0.008/GiB/h.
Each function has a hard timeout so a hang cannot run up the bill.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

DZ_COMMIT = "ab790c198fbce33503358efbbd4187ce9a89adf3"  # dreamzero0/dreamzero main, 2026-04-19
CKPT = "/ckpt"
MODEL_DIR = f"{CKPT}/DreamZero-DROID"
HERE = Path(__file__).parent

vol = modal.Volume.from_name("dreamzero-ckpt", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "libegl1", "libxkbcommon0")
    .run_commands(
        "git clone https://github.com/dreamzero0/dreamzero /opt/dreamzero",
        f"cd /opt/dreamzero && git checkout {DZ_COMMIT}",
        "cd /opt/dreamzero && pip install -e . --extra-index-url https://download.pytorch.org/whl/cu129",
    )
    .pip_install("hf_transfer", "huggingface_hub[hf_xet]")
    .env({
        "HF_HOME": f"{CKPT}/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        # SDPA attention: no flash-attn / TransformerEngine build needed for the test
        "ATTENTION_BACKEND": "torch",
        "PYTHONUNBUFFERED": "1",
    })
    .workdir("/opt/dreamzero")
    .add_local_file(HERE / "dreamzero_instrumented.py", "/root/dreamzero_instrumented.py")
)

app = modal.App("simevals-dreamzero", image=image)


@app.function(volumes={CKPT: vol}, cpu=4, memory=8 * 1024, timeout=90 * 60)
def download():
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download("GEAR-Dreams/DreamZero-DROID", local_dir=MODEL_DIR,
                      ignore_patterns=["tensorrt/*", "*.onnx*", "*.trt"], max_workers=16)
    vol.commit()
    # Upstream's WANPolicyHead __init__ loads these from the Wan2.1 base repo before the
    # DreamZero checkpoint overwrites them (config.json leaves the paths null).
    wan = "Wan-AI/Wan2.1-I2V-14B-480P"
    snapshot_download(wan, allow_patterns=["diffusion_pytorch_model*", "models_t5_umt5-xxl-enc-bf16.pth",
                                           "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                                           "Wan2.1_VAE.pth", "config.json"], max_workers=16)
    snapshot_download("google/umt5-xxl", allow_patterns=["*.json", "*.model", "*.txt"])
    vol.commit()
    print(subprocess.run(["du", "-sh", MODEL_DIR, f"{CKPT}/hf"], capture_output=True, text=True).stdout)


def _gpu_monitor(stop):
    import time
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        rss = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.splitlines()[1].split()[2]
        print(f"[telemetry] gpu {out} | host RAM used {rss} GiB", flush=True)
        stop.wait(60)


@app.function(volumes={CKPT: vol}, gpu="A100-80GB", cpu=8, memory=240 * 1024, timeout=60 * 60)
def selftest(dit_cache: bool = True):
    import threading

    stop = threading.Event()
    threading.Thread(target=_gpu_monitor, args=(stop,), daemon=True).start()
    cmd = ["python", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
           "/root/dreamzero_instrumented.py", "--model-path", MODEL_DIR,
           "--log-root", f"{CKPT}/dz_logs", "--self-test"]
    if not dit_cache:
        cmd.append("--no-enable-dit-cache")
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}).returncode
    stop.set()
    vol.commit()
    import glob

    import numpy as np
    for f in sorted(glob.glob(f"{CKPT}/dz_logs/selftest-*/*.npz")):
        d = np.load(f)
        print(f, {k: d[k].shape for k in d.files})
        if "seq_lens" in d.files:
            print("   seq_lens", d["seq_lens"], "split", d["split_video_action"], "timesteps", d["timesteps"])
            print("   layout (branch, step, seq_len, split_ok):", d["layout"].tolist())
    if rc != 0:
        raise SystemExit(f"self-test exited with {rc}")


IDLE_LIMIT_S = 20 * 60  # stop if no policy query for this long (credit safety)

# FROZEN SERVING CONFIG for all research data (fixed 2026-12-15). Changing any of these changes
# kernels and therefore activations, so never mix data collected under different values. Every
# reply's debug["serving"] records gpu / world_size / attention_backend / dit_cache for checking.
SERVE_GPU = "H100"
SERVE_NPROC = 2  # CFG-parallel: rank 0 = conditional pass, rank 1 = unconditional
# 2 ranks load one after another (see server): ~137 GiB peak + the other rank resident (~15 GiB)
SERVE_MEMORY_GIB = 192


@app.function(volumes={CKPT: vol}, gpu=f"{SERVE_GPU}:{SERVE_NPROC}", cpu=8, memory=SERVE_MEMORY_GIB * 1024,
              timeout=3 * 60 * 60)
def serve(dit_cache: bool = True):
    """Instrumented server (frozen config) behind a raw TCP tunnel; exits after IDLE_LIMIT_S idle."""
    _serve(SERVE_NPROC, dit_cache, IDLE_LIMIT_S)


# Budget option: 1x H100 runs both CFG passes on one GPU, ~2x slower per query (~3.4 s) but about
# half the hourly price and a shorter boot (one rank to load). Its startup check gave the same
# hash as 2-rank serving (2026-12-22), but that's one synthetic query: verify more before mixing
# its activations with frozen-config data. Fine for behaviour runs. Shorter idle limit.
@app.function(volumes={CKPT: vol}, gpu=SERVE_GPU, cpu=8, memory=176 * 1024, timeout=60 * 60)
def serve_1gpu(dit_cache: bool = True):
    _serve(1, dit_cache, 5 * 60)


def _serve(nproc: int, dit_cache: bool, idle_limit_s: int) -> None:
    import glob
    import threading
    import time

    stop = threading.Event()
    threading.Thread(target=_gpu_monitor, args=(stop,), daemon=True).start()
    cmd = ["python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           "/root/dreamzero_instrumented.py", "--model-path", MODEL_DIR, "--port", "8000", "--host", "0.0.0.0",
           "--log-root", f"{CKPT}/dz_logs"]
    if not dit_cache:
        cmd.append("--no-enable-dit-cache")
    gpus = ",".join(str(i) for i in range(nproc))
    proc = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus})
    with modal.forward(8000, unencrypted=True) as tunnel:
        host, port = tunnel.tcp_socket
        print(f"POLICY_TUNNEL {host}:{port}", flush=True)
        last = time.time()
        last_commit = time.time()
        while proc.poll() is None:
            time.sleep(30)
            files = glob.glob(f"{CKPT}/dz_logs/*/chunk_*.npz")
            newest = max((os.path.getmtime(f) for f in files), default=0)
            last = max(last, newest)
            if time.time() - last_commit > 300:
                vol.commit()
                last_commit = time.time()
            if time.time() - last > idle_limit_s:
                print("IDLE LIMIT reached, shutting down", flush=True)
                proc.terminate()
                break
    stop.set()
    vol.commit()
