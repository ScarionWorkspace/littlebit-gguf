#!/usr/bin/env bash
# Phase 5 speed benchmarks (HIP, RX 9070 XT): untrained Qwen3-14B / 32B LittleBit inits plus
# same-size dense baselines, all in the same llama-bench run. Fusion at the default and off
# (GGML_CUDA_LB_FUSION=0). Run on an otherwise idle PC; Windows-side GPU load skews the numbers.
#
# usage: scripts/run_phase5_bench.sh [repetitions]   (from the repo root; default 5)
set -euo pipefail
R=${1:-5}
L=${LLAMA_BIN:-../wt-llama-phase5/build-hip/bin}
G=${GGUF_DIR:-../gguf}
OUT=results/llamacpp
export HSA_ENABLE_DXG_DETECTION=1

lb14=(-m $G/littlebit-qwen3-14b-init-0.55-noitq-Q4_K_M.gguf -m $G/littlebit-qwen3-14b-init-0.55-noitq-Q2_K.gguf
      -m $G/littlebit-qwen3-14b-init-0.55-noitq-f16.gguf -m $G/littlebit-qwen3-8b-0.55bpw-lnone-Q4_K_M.gguf)
base14=(-m $G/qwen3-8b-IQ1_S.gguf -m $G/qwen3-8b-Q2_K.gguf -m $G/qwen3-4b-Q4_K_M.gguf)
lb32=(-m $G/littlebit-qwen3-32b-init-0.55-noitq-Q4_K_M.gguf -m $G/littlebit-qwen3-32b-init-0.55-noitq-Q2_K.gguf
      -m $G/littlebit-qwen3-32b-init-0.55-noitq-f16.gguf)
base32=(-m $G/qwen3-8b-Q2_K.gguf)

bench() {  # name fusion models...
  local name=$1 fusion=$2; shift 2
  echo "== $name (fusion $fusion, -r $R) $(date -Is)"
  if [ "$fusion" = default ]; then unset GGML_CUDA_LB_FUSION; else export GGML_CUDA_LB_FUSION=$fusion; fi
  $L/llama-bench "$@" -ngl 99 -p 512 -n 128 -r "$R" -o json \
    > $OUT/llama-bench_hip_phase5-${name}_fusion-${fusion}.json 2> $OUT/llama-bench_hip_phase5-${name}_fusion-${fusion}.log
}
bench 14b default "${lb14[@]}" "${base14[@]}"
bench 14b 0       "${lb14[@]}"
bench 32b default "${lb32[@]}" "${base32[@]}"
bench 32b 0       "${lb32[@]}"
echo "== done $(date -Is)"
