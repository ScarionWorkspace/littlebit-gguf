# Phase 5 plan: large Qwen3 models (14B, 32B) without training them ourselves

Written 2026-11-30 as a handoff for Claude Code. Base: `main` at `5556cca` (PR #14 merged).
Our own work goes on branch `phase5-large-models`, and a PR is opened only once the
acceptance checks pass.

## Why

Phases 0–4 are done: the 8B runs in llama.cpp (CPU and HIP) and in Ollama, and it is verified against
the reference. The README draws the honest conclusion: at 8B a smaller dense model wins, and the
promising case is **larger models**. No trained large LittleBit checkpoint exists yet. Two projects
are working on one: LittleBitLLM plans Qwen3-14B at 0.55 bpw with 5 epochs (`docs/RELATED.md`), and
Cybertiron is training Qwen3.8-27B.

**Goal of Phase 5:** have the runtime ready for 14B and 32B *before* trained checkpoints appear, and
publish honest size and speed numbers measured on **untrained inits**. A model's size, rank, layout
and speed do not depend on whether it was trained. Only quality (PPL) does.

## Ground rules (unchanged project conventions)

- An untrained init is only for correctness, size and speed. Never report its PPL or its generated
  text as quality. Whole-model tolerance checks need a trained model; inits get layer and step checks
  only (`docs/PROGRESS.md`, tolerance section).
- LittleBit is CC BY-NC 4.0. Import it from `../LittleBit` at run time; never copy its code into this
  repo. No weights, inits or GGUFs are committed or uploaded.
- Nothing goes outside without the user's explicit approval: issues, comments, HF discussions,
  emails, credit applications. For llama.cpp upstream, the user writes posts themselves
  (`AGENTS.md`).
- `docs/PROGRESS.md` stays in German, like the existing entries.
- Hardware: RX 9070 XT 16 GB, Ryzen 7 7800X3D, WSL with **24 GB RAM + 16 GB swap**, ~950 GB free disk.
  The `.venv` torch is the **CPU build**.

## Targets

These are estimates from LittleBit's rank formula with the 0.55 bpw / residual defaults, made the same
way `--dry-run` of the new script makes them. The same calculation reproduces the 8B exactly (ranks
544/208/824, 0.648 bpw linear, 1.33 GiB with Q4_K embeddings and Q6_K lm_head).

| | Qwen3-8B (have) | **Qwen3-14B** | **Qwen3-32B** |
|---|---|---|---|
| layers / hidden / FFN | 36 / 4096 / 12288 | 40 / 5120 / 17408 | 64 / 5120 / 25600 |
| ranks q,o / k,v / gate,up,down | 544 / 208 / 824 | 680 / 216 / 1064 | 848 / 216 / 1152 |
| LittleBit tensors in GGUF | 0.52 GiB (0.648 bpw) | ~0.99 GiB (0.643 bpw) | ~2.24 GiB (0.617 bpw) |
| + embeddings Q4_K, lm_head Q6_K | 1.33 GiB | **~2.0 GiB** | **~3.2 GiB** |
| KV cache F16 at 4k ctx | 0.56 GiB | 0.62 GiB | 1.0 GiB |
| BF16 download | 16.4 GB | 29.5 GB | 65.5 GB |
| same-size dense baselines already in `results/baselines/TABLE.md` | – | Qwen3-8B IQ1_S (2018 MiB), Qwen3-4B Q3_K_S / Q4_K_M | **Qwen3-8B Q2_K (3130 MiB)** |

Both models use the `qwen3` architecture, so neither the converter nor the llama.cpp fork should need
architecture changes. Verify this, don't assume it. The config values above come from memory; the
script's `--dry-run` prints the real ones.

Headline comparison for later: **LittleBit Qwen3-32B is the same file size as Qwen3-8B Q2_K.** Phase 5
measures speed at that size now, and PPL follows once a trained checkpoint exists.

---

## WP0: Finish open items from PROGRESS (check first; they may already be done)

From "Nächster Schritt" (2026-11-23): merge llama.cpp#2 and #3, regenerate the Ollama patch with
`scripts/make_ollama_patch.sh` (ollama#1 only contains #2), and ask luben93 to re-measure. Merging
and posting count as outside actions: list what is open and ask the user before doing any of it.

## WP1: Streaming init (`scripts/make_littlebit_init_streaming.py`, draft included)

**Problem.** `make_littlebit_init.py` loads the whole dense model in BF16 and patches it in memory.
That needs about 30 GB for the 14B and about 66 GB for the 32B, plus LittleBit's FP32 temporaries,
which is far beyond 24 GB.

**Draft design** (see the docstring): build a meta-device skeleton to get the exact names and order
from `named_modules()`. Then convert one `nn.Linear` at a time, using LittleBit's own
`apply_littlebit_patch` on a wrapper with the same qualified name, and write one safetensors shard
per decoder layer plus `model.safetensors.index.json`. The output format is unchanged, so
`littlebit_ref.checkpoint` and the converter already read sharded checkpoints via the index.

The draft was written without access to torch or the models, so it is untested. Expect small fixes.

Steps and acceptance:

1. **Dry run.** Run `--dry-run` on Qwen3-0.6B and Qwen3-8B. The ranks must equal those of the
   existing 0.6B init and of the 8B checkpoint (544/208/824). Then run it on 14B and 32B (config
   files only, no download needed beyond `config.json`) and update the table above.
2. **Equality with the old script (0.6B, global RNG stream, ITQ on).** Run it into
   `../models/qwen3-0.6b-lb-init-0.55-stream` and compare with `../models/qwen3-0.6b-lb-init-0.55`:
   same key set, and every tensor `torch.equal`. Write a small `scripts/compare_checkpoints.py` for
   this: iterate over both checkpoints with the `_open_all` helper in `littlebit_ref/checkpoint.py`
   (it already handles single files and sharded indexes), and report missing or extra keys and the
   first differing tensor.
   - If they are **equal**: done, and the golden files stay valid for stream inits.
   - If **only float values differ**: the RNG stream diverges. Likely causes are that
     `from_pretrained` in the old script consumed RNG before the patch, or that the module order
     differs. Investigate for at most 1 hour. If that doesn't resolve it, use the **fallback
     acceptance**: same keys, shapes and ranks, and a per-linear relative reconstruction error
     `‖W − dense()‖/‖W‖` within ±1 % of the old init's for every layer (`LBLinear.dense()` exists),
     plus step 3 below. Record the reason in PROGRESS.
   - If **keys or shapes differ**: that's a bug; fix it.
3. **Pipeline on the stream init (0.6B):** convert to GGUF, then run `tests/test_gguf_roundtrip.py`
   (pointed at the new init) and `scripts/check_llamacpp_steps.py` (block 0, FA off). Thresholds must
   be the same as for the old init.
4. **Resume.** Use `--per-layer-seed --resume`, kill the run after a few layers, resume, and check
   that the result converts and passes step 3. Shards are written as `.tmp` and renamed, so a killed
   run leaves no half shard.
5. **Cost on 14B (first 2–3 layers are enough; the script prints an ETA)** with
   `/usr/bin/time -v`: peak RSS (target < 8 GB) and minutes per layer, with `--use-itq 1` and with
   `--use-itq 0`. Write both into PROGRESS. My guess, untested: Joint-ITQ (50 iterations with an r×r
   SVD per path) dominates on the CPU, and a full 32B with ITQ could take most of a day.
   **For size and speed runs use `--use-itq 0`**: ITQ changes values, not ranks, shapes or size. Use
   ITQ only if a later quality-related test needs it.

Note: LittleBit's init code runs on the GPU automatically when `torch.cuda.is_available()`. With a
ROCm PyTorch (WP5a) the init should get much faster. This is not required for Phase 5.

## WP2: Converter memory (required for 32B, useful for 14B)

**Problem.** `load_checkpoint` reads all raw tensors into a dict and unpacks every sign matrix to
int8, 1 byte per sign. That's roughly 7 GB for the 14B and 16–17 GB for the 32B, on top of the packed
words, the BF16 embeddings and the GGUF writer's buffers. The 8B already needs 12 GB, so the 32B will
not fit in 24 GB without swapping heavily.

**Fix.** Go straight from LittleBit's packed int32 words to Q1_0 bytes, with no unpacking:
- `littlebit_ref/packing.py` (included) adds `packed_to_q1_0(packed, ncols, scales, row_len)`.
  It inverts the bytes, clears LittleBit's +1 padding bits and the rank padding, and adds the FP16
  block scales. **This was tested here to be byte-identical** to the current
  `q1_0_raw(unpack_signs(...))` for all the 8B/14B/32B ranks, the hidden sizes, ranks that aren't
  multiples of 8 or 32, and signed-zero scales. `tests/test_packed_q1_0.py` (included) runs the same
  check in pytest against the real `q1_0_raw`.
- Add a packed mode to `load_checkpoint` (for example `unpack=False`). It keeps the packed words and
  `ncols` per path, and it reads tensors lazily per prefix through `safe_open` instead of
  `dict(_open_all(path))`. Scales must be computed **exactly as today** (float64, `l = v1*u2`, the
  `l_round` handling), so that the FP16 rounding stays identical. Only the sign handling changes.
  Leave the reference model and the tests on the existing unpacked path.
- The converter uses the packed mode. Keep `q1_0_raw` for the tests.

Acceptance:
- The GGUF bytes (sha256) are **identical** before and after for: the 8B with `--l-round none`, the
  8B with `--l-round bf16`, and the 0.6B init. Run `tests/test_gguf_roundtrip.py` and
  `tests/test_packed_q1_0.py` and make sure both are green.
- Peak RSS for the 8B (`/usr/bin/time -v`) drops clearly below 12 GB. Record before and after.

## WP3: 14B, then 32B, end to end

Do the 14B first and the 32B only once the 14B is fully green.

1. `hf download Qwen/Qwen3-14B --local-dir ../models/Qwen3-14B` (and later `Qwen3-32B`).
2. Init with `--eff-bit 0.55 --use-itq 0 --per-layer-seed --resume`, into
   `../models/qwen3-14b-lb-init-0.55-noitq`.
3. Convert (`--outtype f16`), then run `llama-quantize` to Q4_K_M and Q2_K, then
   `gguf_size_report.py`. Compare the sizes with the table above.
4. Load with `llama-completion -ngl 99` on HIP. Every projection in every layer must take the
   LittleBit path, with no dense fallback and no missing tensor. The text will be gibberish, which is
   expected.
5. **Correctness (layer level):** `check_llamacpp_steps.py` on block 0, with FA off, on CPU and HIP.
   It currently loads the whole checkpoint twice (FP32 and FP64), which won't fit for 32B. Add a
   "first N layers only" option to `load_checkpoint` and `Qwen3Ref` (filter the
   `model.layers.{i}` prefixes) and use `N=1`. Thresholds are as for the 8B: about 1e-7 against the
   simulation up to the first Q8 flip.
6. **Kernel tests:** add the new shapes (hidden 5120; ranks 680/216/1064 and 848/216/1152; FFN
   17408/25600) to the fork's `test-backend-ops` Q1_0 cases and to the fused-path tests, the same way
   it was done for the 8B shapes (101/101). The fused path has to handle ranks that aren't multiples
   of 32 (680, 1064 and 848 aren't).
7. **Speed:** run `llama-bench -ngl 99 -p 512 -n 128 -r 3 -o json` with fusion at the default and
   with `GGML_CUDA_LB_FUSION=0`, and `lb_bench_linear` per new projection shape (`PROFILING.md`
   style). Measure CPU tg once for reference. Also run Ollama with a copy of the Modelfile for the
   14B.
8. **Results:** `results/llamacpp/*-14b-*`, `*-32b-*`. Add rows to `results/baselines/TABLE.md`
   marked **"untrained init: size/speed only, PPL n/a"** (adjust `compare_table.py` if needed).

What to expect, only as a sanity check: the 32B has 64 layers against the 8B's 36, so it launches
roughly 1.8× the kernels per token. Its tg will likely land clearly below the 8B's 146 t/s. The
interesting number is how it compares with Qwen3-8B Q2_K (130 t/s) at the same file size. If it's
far behind, that's the next kernel-tuning target (`PROFILING.md`: still about 100 GB/s on the large
projections).

## WP4: Documentation

- README: Phase 5 row, a short "Large models (untrained init)" results block with the disclaimer,
  and the streaming init in the quickstart.
- `docs/FORMAT.md`: nothing should change. If anything did, that's a red flag.
- `docs/PROGRESS.md` (German): decisions, measurements, deviations from this plan.
- Then open the PR `phase5-large-models` → `main`.

## WP5: Getting trained checkpoints (parallel; every outside step needs the user)

a) **Our own training: see `docs/TRAINING_PLAN.md`** (T0 ROCm PyTorch → T1 reproduce a 0.6B recipe
   → T2 checkpoint to GGUF → T3 official code locally and the signs-only experiment → T4 cloud
   runbook → T5 credits). Once T0 works, time the streaming init from WP1 on the GPU as well.

b) **Contacts (drafts only, the user decides and sends):**
   - LittleBitLLM (planning Qwen3-14B at 0.55 bpw). Offer: littlebit-gguf runs Qwen3-14B-shaped
     LittleBit GGUFs in llama.cpp and Ollama on AMD, with numbers from WP3. Ask: early access to a
     checkpoint or intermediate checkpoints, so PPL can be measured on release day.
   - Cybertiron (Qwen3.8-27B QAT). Note that DeltaNet needs new architecture work in our fork; ask
     about timing and the format.

c) **AMD credits:** covered in `docs/TRAINING_PLAN.md`, T4–T5. Activate only once the cloud runbook
   is tested.

## Order and time boxes

WP0 (ask) → WP1 (0.6B equality; investigate for at most 1 h, then use the fallback) → WP2 → WP3
14B → WP3 32B → WP4. Training T0 runs in parallel with WP1/WP2 (those are mostly CPU work); long
training runs pause for WP3's benchmarks (see the order in `TRAINING_PLAN.md`). Report to the user
after WP1, after WP2, and after each model in WP3, with a short summary and the numbers.

## Risks and things to watch

- `AutoModelForCausalLM.from_config` on the meta device with transformers 4.57: check that it
  allocates nothing and consumes no RNG. If the equality in WP1.2 fails, this is the first suspect.
- Disk: the 32B needs 65.5 GB BF16, about 6 GB for the init, about 5 GB for the GGUF F16, plus the
  quants. That's fine with ~950 GB free. Delete the BF16 originals only with the user's OK.
- WSL may OOM-kill without a clear message. Watch `dmesg` or `free -h` and lower `--threads` if a
  layer's temporaries plus the page cache get tight.
- With a ROCm torch, the LittleBit init uses the GPU, and its numerics may differ slightly from the
  CPU's. Don't compare CPU and GPU inits for equality.
