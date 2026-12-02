#!/bin/bash
# T1 main run (docs/TRAINING_PLAN.md): mgiachetti/little-bit's C4 recipe on Qwen3-0.6B at 0.55 BPW,
# ~107M tokens (100M C4 + 4x WikiText-2), 26,000 steps x 4096 tokens. Reference: PPL 36.43 (+-10 %).
#
# Same flags as their scripts/qwen_c4.sh, plus TORCHDYNAMO_DISABLE=1: on torch 2.11 (ROCm) the
# compiled LittleBit factors get no gradient for U and V (docs/PROGRESS.md, 2026-12-02).
# Checkpoints every 250 steps; after a crash it restarts and resumes (up to 20 attempts).
#
# Layout (next to this worktree): ../little-bit, ../.venv-rocm-t1, ../models/Qwen3-0.6B.
# usage: setsid nohup scripts/run_t1_main.sh >/dev/null 2>&1 < /dev/null &
#        progress: tail ../t1-main/train.log
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(dirname "$HERE")"
LOG="$WORK/t1-main/train.log"
mkdir -p "$WORK/t1-main"
cd "$WORK/little-bit" || exit 1
export HSA_ENABLE_DXG_DETECTION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHDYNAMO_DISABLE=1
PY=../.venv-rocm-t1/bin/python

# Gate: with compile disabled, U and V must get real gradients (prints rel. errors and norms).
CHK="$WORK/t1-main/grad_check.log"
$PY "$HERE/scripts/check_littlebit_compile_grads.py" > "$CHK" 2>&1
if ! grep -q "GPU eager vs CPU eager" "$CHK" || grep -q "vs 0.000e+00" "$CHK"; then
  echo "ABORT $(date -Is): gradient check failed or a factor gets zero gradient, see $CHK" >> "$LOG"; exit 2
fi

for attempt in $(seq 1 20); do
  echo "=== attempt $attempt start $(date -Is)" >> "$LOG"
  $PY train.py --model ../models/Qwen3-0.6B --init itq --bpw 0.55 --kv-rank-mult 1 \
    --grad-ckpt --mse-norm --mse-skip-first 1 \
    --seq-len 2048 --batch-size 1 --grad-accum 2 --lr 8e-5 --steps 26000 \
    --c4-mtokens 100 --wiki-repeat 4 \
    --eval-every 1000 --eval-batches 20 --ckpt-every 250 --tag c4 \
    >> "$LOG" 2>&1 && { echo "DONE $(date -Is)" > "$WORK/t1-main/done"; exit 0; }
  echo "=== attempt $attempt failed $(date -Is), restarting in 60s" >> "$LOG"
  sleep 60
done
echo "GAVE UP $(date -Is)" > "$WORK/t1-main/done"
