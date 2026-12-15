#!/usr/bin/env bash
# Runs ON the sim box (Ubuntu 22.04 Base DLAMI, driver 570). Idempotent: safe to re-run.
# Installs system libs Isaac Sim needs, uv, the Python env, then runs the sim-only smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."

driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
case $driver in
  570.*|575.*|580.*) ;;
  *) echo "WARNING: driver $driver is untested; Isaac Sim 5.0 is known to crash on 620.x" >&2 ;;
esac

# apt can be locked for a few minutes after boot by unattended-upgrades
sudo systemd-run --property="After=apt-daily.service apt-daily-upgrade.service" --wait /bin/true
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -qq \
  libxt6 libglu1-mesa libsm6 libice6 libxrandr2 libxi6 libxinerama1 libxcursor1 libxkbcommon0 \
  libegl1 ffmpeg rsync

grep -q OMNI_KIT_ACCEPT_EULA ~/.bashrc || echo 'export OMNI_KIT_ACCEPT_EULA=YES' >> ~/.bashrc
export OMNI_KIT_ACCEPT_EULA=YES

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync

# Scene USDs (~GBs, not in git). sim_box.sh's rsync excludes assets/ so they survive re-syncs.
[[ -d assets ]] || uvx hf download owhan/DROID-sim-environments --repo-type dataset --local-dir assets

# First launch compiles shaders (~5 min); later launches take ~1 min. Non-zero exit on failure.
.venv/bin/python scripts/sim_smoke.py --scene 1 --out-dir smoke_out 2>&1 | tee smoke_out.log | grep "^SMOKE"
grep -q "^SMOKE OK" smoke_out.log || { echo "PROVISION FAILED: see ~/sim-evals/smoke_out.log" >&2; exit 1; }
echo "PROVISION OK: frames in ~/sim-evals/smoke_out"
