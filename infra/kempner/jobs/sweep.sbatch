#!/bin/bash
# One sweep worker per array task: a DreamZero server (CFG-parallel, one branch per GPU) plus one
# Isaac Sim worker that shares GPU 0, talking over localhost on the same node.
#
#   kctl.sh submit sweep SPEC=sweeps/e1_strength.toml -- --array=0-7
#
# Every task of the array must see the same task count, so give --array=0-(N-1) without gaps;
# rerunning the same array resumes (finished cells are skipped). Add %K (e.g. --array=0-7%4) to
# cap how many tasks run at once.
#SBATCH --job-name=se-sweep
#SBATCH --partition=kempner_rtx
#SBATCH --exclude=holygpu7c2313  # uncorrectable ECC (2026-12-23); remove when FASRC fixes it
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=0-12:00:00
#SBATCH --signal=B:TERM@180
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
: "${SPEC:?pass SPEC=sweeps/<name>.toml}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
NAME=$(sed -n 's/^name *= *"\(.*\)"/\1/p' "$REPO/$SPEC")
: "${NAME:?no double-quoted name = \"...\" line in $SPEC}"
# the spec's kind picks the client that talks to this task's server
KIND=$(sed -n 's/^kind *= *"\(.*\)"/\1/p' "$REPO/$SPEC")
case "$KIND" in
  screen) CLIENT=scripts/screen_modifiers.py ;;  # open-loop screen
  check) CLIENT=scripts/check_controls.py ;;     # exactness checks with recorded inputs
  invert) CLIENT=scripts/invert_chunks.py ;;     # E6 flow-reversal round trips + B1 noise split
  *) CLIENT=scripts/sweep_worker.py ;;           # closed-loop sweep
esac
SWEEP_DIR=$RUNS/$NAME
mkdir -p "$SWEEP_DIR/server_logs" "$DZ_LOGS/$NAME"

# The shard count belongs to the sweep, not to this submission: the first submission (the full
# array, --array=0-(N-1)) records N in $SWEEP_DIR/n_tasks; reruns of any subset (--array=3) read it.
# N_TASKS=<n> overrides, but must agree with a recorded value.
if [ -f "$SWEEP_DIR/n_tasks" ]; then
  RECORDED=$(cat "$SWEEP_DIR/n_tasks")
  if [ -n "${N_TASKS:-}" ] && [ "$N_TASKS" != "$RECORDED" ]; then
    echo "N_TASKS=$N_TASKS but $SWEEP_DIR was sharded over $RECORDED tasks"; exit 2
  fi
  N_TASKS=$RECORDED
else
  N_TASKS=${N_TASKS:-$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))}
  echo "$N_TASKS" > "$SWEEP_DIR/n_tasks.$TASK.tmp" && mv -n "$SWEEP_DIR/n_tasks.$TASK.tmp" "$SWEEP_DIR/n_tasks"
  rm -f "$SWEEP_DIR/n_tasks.$TASK.tmp"
  N_TASKS=$(cat "$SWEEP_DIR/n_tasks")
fi

JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}
mkdir -p "$JOBDIR"
SERVER_PID=""; WORKER_PID=""
cleanup() {
  for pid in $WORKER_PID $SERVER_PID; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null; rm -rf "$JOBDIR"
}
trap cleanup EXIT
trap 'echo "SIGTERM (time limit near): stopping; rerun the array to resume"; exit 143' TERM

# A free localhost port (tasks of one array can share a node).
# Fail fast on a faulty GPU (seen: uncorrectable ECC on holygpu7c2313) instead of a confusing
# CUDA traceback minutes later. Exit 75 marks "bad node": resubmit with --exclude=<node>.
if ! ECC=$(nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total --format=csv,noheader) \
   || grep -qvE ', (0|\[N/A\])$' <<<"$ECC"; then
  echo "BAD GPU on $(hostname): ${ECC:-nvidia-smi failed}"; exit 75
fi
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
SERVER_LOG=$SWEEP_DIR/server_logs/task${TASK}-${SLURM_JOB_ID}.log
echo "task $TASK/$N_TASKS on $(hostname), GPUs $CUDA_VISIBLE_DEVICES, port $PORT, sweep $SWEEP_DIR"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader

# 1. Policy server (loads in ~5 min; the Isaac app launches meanwhile, the client retries for 30 min: concurrent loads are slower).
HF_HOME=$CKPT/hf HF_HUB_OFFLINE=1 apptainer exec --nv --pwd /opt/dreamzero "$IMAGES/dreamzero.sif" \
  torchrun --standalone --nproc_per_node=2 "$REPO/server/dreamzero_instrumented.py" \
    --model-path "$CKPT/DreamZero-DROID" --port "$PORT" --log-root "$DZ_LOGS/$NAME" \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# 2. Isaac worker on GPU 0. Kit's shader/texture caches persist per task index between reruns.
export XDG_CACHE_HOME=$SCR/cache/kit-task$TASK
mkdir -p "$XDG_CACHE_HOME"
cd "$REPO"
set +e
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} apptainer exec --nv "$IMAGES/sim.sif" \
  "$UV_PROJECT_ENVIRONMENT/bin/python" "$CLIENT" \
    --spec "$REPO/$SPEC" --sweep-dir "$SWEEP_DIR" --n-tasks "$N_TASKS" --task "$TASK" \
    --host 127.0.0.1 --port "$PORT" &
WORKER_PID=$!
# The server's startup self-check (bit-exact reference actions) decides whether this task's data
# may be pooled with other runs: record the verdict, and stop the task on a MISMATCH.
mkdir -p "$SWEEP_DIR/workers"
( l=""; for _ in $(seq 360); do l=$(grep -m1 "STARTUP CHECK" "$SERVER_LOG" 2>/dev/null) && break; sleep 5; done
  echo "${l:-no STARTUP CHECK line within 30 min}" > "$SWEEP_DIR/workers/startup-task${TASK}-${SLURM_JOB_ID}.txt"
  case "$l" in *MISMATCH*) echo "STARTUP CHECK MISMATCH: stopping task $TASK (its data must not be pooled)"; kill $WORKER_PID ;; esac
) &
WATCH_PID=$!
wait $WORKER_PID
rc=$?
kill $WATCH_PID 2>/dev/null || true
set -e
grep -E "STARTUP CHECK|serving config|Traceback|Error" "$SERVER_LOG" | head -5 || true
echo "worker exit $rc"
exit $rc
