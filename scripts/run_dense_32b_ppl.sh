#!/usr/bin/env bash
# Dense Qwen3-32B Q4_K_M: WikiText-2 PPL with the LittleBit method (scripts/ppl_littlebit_method.py),
# with partial GPU offload because the model (~19 GiB) does not fit into 16 GB VRAM.
#
# Same pipeline as run_dense_baselines.sh, with one deviation: the BF16 model (65 GB) fits neither
# into VRAM nor RAM, so the importance matrix is computed on a Q6_K (no imatrix needed for Q6_K,
# practically lossless for activation statistics) instead of on BF16. Same calibration data
# (wikitext2-train, c 512, 200 chunks).
#
# n_gpu_layers is computed from the tensor sizes in the GGUF and the free VRAM, so that nothing
# spills into shared GPU memory (under WSL/WDDM that does not fail, it just gets very slow).
# GPU steps wait until the T0 smoke test (scripts/rocm_smoke_test.py) has finished.
# Resumable: every step is skipped when its output exists, the PPL run uses --resume.
#
# usage (from the repo root): scripts/run_dense_32b_ppl.sh
set -euo pipefail
cd "$(dirname "$0")/.."
W=..
L=$W/llama.cpp/build-hip/bin
export HSA_ENABLE_DXG_DETECTION=1
HF=$W/models/Qwen3-32B
P=qwen3-32b
BF16=$W/gguf/$P-bf16.gguf
Q6=$W/gguf/$P-Q6_K.gguf
IMAT=$W/gguf/$P.imatrix.gguf
Q4=$W/gguf/$P-Q4_K_M.gguf
OUT=results/baselines/ppl_wikitext2_s2048_$P-Q4_K_M.json
LOG=$W/dense-32b.log
ts() { date -Is; }

# max n_gpu_layers so that the offloaded blk.* tensors stay below (free VRAM - reserve)
fit_ngl() {  # gguf reserve_gib
  local free
  free=$($W/.venv-rocm/bin/python -c "import torch; print(torch.cuda.mem_get_info()[0])")
  $W/.venv/bin/python - "$1" "$free" "$2" <<'EOF'
import re, sys
sys.path.insert(0, "../llama.cpp/gguf-py")
import gguf
r = gguf.GGUFReader(sys.argv[1]); free = int(sys.argv[2]); reserve = float(sys.argv[3]) * 2**30
per = {}
for t in r.tensors:
    m = re.match(r"blk\.(\d+)\.", t.name)
    if m: per[int(m[1])] = per.get(int(m[1]), 0) + int(t.n_bytes)
budget, used, n = free - reserve, 0, 0
for i in sorted(per):
    if used + per[i] > budget: break
    used += per[i]; n += 1
print(n, file=sys.stdout)
print(f"fit_ngl: free {free/2**30:.2f} GiB, reserve {reserve/2**30:.1f}, {n}/{len(per)} layers = {used/2**30:.2f} GiB",
      file=sys.stderr)
EOF
}

wait_gpu() {
  while pgrep -f "scripts/rocm_smoke_test.py" >/dev/null; do sleep 30; done
}

echo "== start $(ts)"
if [ ! -f $BF16 ]; then
  echo "== convert BF16 $(ts)"
  $W/.venv/bin/python $W/llama.cpp/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $BF16.tmp && mv $BF16.tmp $BF16
fi
if [ ! -f $Q6 ]; then
  echo "== quantize Q6_K $(ts)"
  $L/llama-quantize $BF16 $Q6.tmp Q6_K 16 > $W/gguf/quant-$P-Q6_K.log 2>&1 && mv $Q6.tmp $Q6
fi
wait_gpu
if [ ! -f $IMAT ]; then
  NGL=$(fit_ngl $Q6 2.0)
  echo "== imatrix on Q6_K, ngl $NGL $(ts)"
  $L/llama-imatrix -m $Q6 -f $W/datasets/wikitext2-train.txt -o $IMAT.tmp.gguf -ngl $NGL -c 512 --chunks 200 \
    > $W/gguf/imatrix-$P.log 2>&1 && mv $IMAT.tmp.gguf $IMAT
fi
if [ ! -f $Q4 ]; then
  echo "== quantize Q4_K_M with imatrix $(ts)"
  $L/llama-quantize --imatrix $IMAT $BF16 $Q4.tmp Q4_K_M 16 > $W/gguf/quant-$P-Q4_K_M.log 2>&1 && mv $Q4.tmp $Q4
fi
wait_gpu
# reserve: KV cache (2048 ctx, ~0.5 GiB), compute buffers for a 2048-token ubatch, safety margin
NGL=$(fit_ngl $Q4 3.0)
echo "== PPL (LittleBit method), ngl $NGL $(ts)"
$W/.venv/bin/python scripts/ppl_littlebit_method.py --gguf $Q4 --tokenizer $HF --ngl $NGL --threads 8 \
    --tool tools/bin/lb_dump_logits-build-hip --out $OUT --resume --batch-windows 16
echo "== done $(ts)"
$W/.venv/bin/python -c "import json; r=json.load(open('$OUT')); print('PPL', r['ppl'], r['n_chunks_done'], '/', r['n_chunks_total'])"
