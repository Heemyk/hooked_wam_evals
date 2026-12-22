"""Cross-boot reproducibility diagnostic on the frozen serving config (see server/repro_diag.py).

  modal run server/modal_diag.py --boot-label boot1
  modal run server/modal_diag.py --boot-label boot2     # then compare the two DIAG logs / JSONs

Each run is one boot: ~4 min load + ~6 short queries, then exits (~$1.70 on 2x H100).
"""

from __future__ import annotations

import os
import subprocess

import modal
from modal_app import CKPT, HERE, MODEL_DIR, SERVE_GPU, SERVE_MEMORY_GIB, SERVE_NPROC, image, vol

app = modal.App("simevals-repro-diag",
                image=image.add_local_file(HERE / "repro_diag.py", "/root/repro_diag.py")
                           .add_local_file(HERE / "modal_app.py", "/root/modal_app.py"))


@app.function(volumes={CKPT: vol}, gpu=f"{SERVE_GPU}:{SERVE_NPROC}", cpu=8,
              memory=SERVE_MEMORY_GIB * 1024, timeout=40 * 60)
def diag(boot_label: str = "boot") -> None:
    out_dir = f"{CKPT}/dz_diag"
    cmd = ["python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={SERVE_NPROC}",
           "/root/repro_diag.py", "--model-path", MODEL_DIR, "--out-dir", out_dir, "--boot-label", boot_label]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(SERVE_NPROC)),
           # every (re)compile must re-autotune: no on-disk inductor/autotune cache reuse
           "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1"}
    rc = subprocess.run(cmd, env=env).returncode
    vol.commit()
    print(f"DIAG exit code {rc}", flush=True)


@app.local_entrypoint()
def main(boot_label: str = "boot") -> None:
    diag.remote(boot_label)
