# Training plan: from "no training at all" to well-spent cloud credits

Written 2026-11-30 as a handoff for Claude Code. It complements `docs/PHASE5_PLAN.md`; WP5 there
points here.

## Goal

Spend the free AMD credits (about $100 ≈ 50 h of one MI300X with 192 GB) only on compute, never on
debugging. To get there, everything runs at home first: ROCm training, a published recipe reproduced,
a checkpoint taken all the way to a verified GGUF, and the official training code tested on 0.6B.

What the credits are for (in priority order):
1. **Measure, in hour 1:** real throughput and memory for 8B, plus a one-step test on 14B and 32B.
   This turns every later compute request into a measured number instead of a guess.
2. **Learn how much more training helps the 8B:** continue the community 8B from 0.5 to 1–2 epochs
   (about 10–25 GPU-hours), but only if T3 shows that continuing from a signs-only checkpoint works.
3. **Fully train a 1.7B** with whatever hours are left.

A trained 32B is explicitly **not** a goal for these credits. By rough estimate it needs about
350 GPU-hours, and more memory than one card has.

## Ground rules

- Same as in PHASE5_PLAN: no LittleBit code in this repo (import it at run time), nothing to the
  outside without the user's OK, PROGRESS in German.
- Applying for credits, activating them and starting paid machines are **user decisions**. Claude
  Code prepares; the user clicks.
- **The GPU is shared with Phase 5.** Long training runs must checkpoint and be resumable, so they
  can be paused for the WP3 benchmarks. Never benchmark while training is running, because the
  numbers would be wrong.
- Publishing trained weights (for example on Hugging Face) is a separate user decision: LittleBit is
  CC BY-NC 4.0, and the base models have their own licenses.

---

## T0: PyTorch training on ROCm under WSL (an evening or two)

Training works only if this works, and it is the least-tested part of the setup.

1. A **separate** venv `../.venv-rocm`; `../.venv` (CPU torch) stays as it is. Install PyTorch for
   ROCm following AMD's current instructions for ROCm on Radeon under WSL, matching the installed
   ROCm 7.2.4 (`docs/SETUP.md`). Environment as in SETUP (`HSA_ENABLE_DXG_DETECTION=1` and so on).
2. `scripts/rocm_smoke_test.py`, which reports and saves `results/training/rocm_smoke.json`:
   - device name (gfx1201), torch and HIP versions, free VRAM
   - bf16 matmul 8192×8192: achieved TFLOPS
   - one real training step of HF Qwen3-0.6B in bf16, with gradient checkpointing and AdamW:
     loss, peak memory, step time
   - `torch.svd_lowrank` on 5120×25600 with q=1152 (for the GPU init in PHASE5 WP1)
   - a 30-minute loop of training steps to catch WSL hangs or driver resets
3. Acceptance: everything runs, there's no hang in 30 minutes, and the loss is finite and goes down
   over the loop. Write the versions and numbers into SETUP.md and PROGRESS.
4. If WSL is unstable: stop and report. The fallback is booting native Ubuntu, which is the user's
   decision.

Bonus: with ROCm torch, LittleBit's init code uses the GPU automatically, so the streaming init from
PHASE5 WP1 gets much faster. Don't compare GPU inits with CPU inits for byte equality.

## T1: Reproduce a published recipe on Qwen3-0.6B (a few days, mostly unattended)

Use `mgiachetti/little-bit` (MIT, plain PyTorch, no DeepSpeed). Its README says the Qwen3 recipe
fits in 8 GB. Clone it as a sibling repo (`../little-bit`); add it to `scripts/setup_workspace.sh`
as an optional clone.

1. Install it into `.venv-rocm` and run its tests (`python -m pytest tests`). It doesn't mention
   ROCm; device selection should work, since ROCm torch reports itself as `cuda`.
2. **300-step sanity run** with their Qwen3-0.6B recipe (ITQ init, 0.55 bpw, sink-aware loss,
   seqlen 2048). Their published PPL after 300 steps is **820** (WikiText-2, their evaluation).
   Acceptance: the same order of magnitude with the same evaluation method. 300 steps is noisy; the
   point is to catch broken setups, not to match exactly.
3. **Real run, about 107M tokens**, resumable checkpoints (`--ckpt-every`). Their reference is
   **PPL 36.43**, measured after about 66.5 h on a GTX 1080. Acceptance: within about ±10 % of that,
   since data order and hardware differ. Record tokens per second; every cost estimate later is based
   on it.
4. Optional, only if time and GPU allow: their 1B-token setting (PPL 30.64 on an L40S in about 72 h).

## T2: Close the loop to GGUF (1–2 evenings)

mgiachetti's checkpoints (`runs/<run>/littlebit.pt`) store **FP32 latents** in its own format.
Compatibility with Samsung's packed format is unconfirmed.

1. Read their model code and write down the parametrization: which tensors become U, V, u1, u2, v1,
   v2, the residual path, and which sign function is used at inference (sign(0) := +1?). If it
   differs from Samsung's, map it mathematically and document the mapping (`docs/FORMAT.md`, new
   section "Import from mgiachetti/little-bit").
2. `scripts/export_little_bit.py` (our code, MIT): their checkpoint → our packed LittleBit checkpoint
   layout (`*_packed`, `*_shape`, `u1/u2/v1/v2[_R]`, `littlebit_config.json`, tokenizer, config).
   Packing via `littlebit_ref/packing.pack_signs`.
3. Acceptance, in this order (stop at the first failure):
   - per layer: their module's forward vs `littlebit_ref` `LBLinear` on random input,
     rel ≤ 1e-5 (FP32)
   - whole model: their PPL evaluation vs our Python reference on the same windows, rel ≤ 1e-4
   - GGUF: `convert_littlebit_to_gguf.py` → `ppl_littlebit_method.py` in llama.cpp (HIP) within
     tolerance tier 2 (0.5 %) of their own number
   - run it once in Ollama
4. Add `results/training/` with the run's config, tokens/s, PPL in all three places, and size.

## T3: Official LittleBit training on 0.6B, locally

The cloud runs on the 8B continue the community checkpoint, which was trained with Samsung's code,
so that code has to work before paid hours.

1. Environment: LittleBit's `requirements.txt` pins `torch==2.6.0`. Use the ROCm torch from T0
   instead, and check what breaks. It needs **DeepSpeed** (configs `zero.json`, `zero3.json`,
   `zero3_inference.json` for the teacher). `bitsandbytes` and `mpi4py` are in requirements but not
   imported anywhere in the `.py` files: try without them first. Use DeepSpeed's ROCm build.
2. A short single-GPU KD run on Qwen3-0.6B (teacher plus student both fit). Acceptance: the loss goes
   down, and the saved checkpoint converts with our converter and loads in llama.cpp.
3. **Signs-only continuation experiment.** This decides whether the 8B continuation is worth credits.
   - `main.py` has no resume from a packed checkpoint. Write `scripts/continue_from_packed.py` in the
     style of `make_littlebit_init.py`: it imports LittleBit at run time, builds the student,
     loads the packed signs as the latents (±1, like LittleBit's own inference loader does) and the
     scales as stored, then hands over to LittleBit's trainer.
   - Experiment: train run A for N steps. Continue for M more steps from (B1) A's full-precision
     state and from (B2) A's packed (signs-only) checkpoint. Use the same data, seed and LR schedule
     for the M steps.
   - Decision rule, to set before running: if B2's eval loss after M steps is within about 2 % of
     B1's, the 8B continuation is worth doing. Otherwise skip it and spend those credits on the 1.7B.
   - Note: with SmoothSign, the latents' magnitude affects the gradient, so B2 restarting at ±1 is
     exactly the effect being measured.

## T4: Cloud runbook, written and tested before any credit is activated

A folder `cloud/`, in this repo, MIT:

- `setup.sh`: AMD's ROCm PyTorch Docker image with a pinned tag; clone our repo, LittleBit and
  (optionally) little-bit at pinned commits; install DeepSpeed and the requirements. It must run
  unattended and be idempotent.
- **Data:** tokenize locally with LittleBit's `prepare_dataset` (`--dataset_prepared`), pack it, and
  upload it once. No paid time spent preprocessing.
- `run.sh`: the training command; a checkpoint every 30 minutes to storage that survives the machine
  being destroyed, or copied home; a log of tokens/s and GPU memory.
- **Auto-shutdown:** power off when the run ends, plus a watchdog that powers off if GPU usage is 0
  for 20 minutes. Credits burn while a machine idles.
- `hour1.sh`: the measurement plan from "Goal" item 1. The 8B with the official code: tokens/s and
  peak memory for a few hundred steps. 14B and 32B: one step each, recording where they run out of
  memory on one card.
- Test `setup.sh` and `run.sh` locally as far as possible: at least in a plain Ubuntu container
  (CPU) for install and syntax errors, and `run.sh` against the 0.6B on the home GPU.
- A cost table: hours planned per stage, with a reserve of at least 5 h that is never planned in.

## T5: Credits (user actions marked with 👤)

1. 👤 Join the AMD AI Developer Program and request the credits. Approval takes a few days, so this
   can happen as early as T1. Claude Code can draft a short project description; the user edits it
   and sends it.
2. 👤 Activate only when T4 is finished. **Credits expire 30 days after activation.**
3. Hour 1 → measurements → write them into PROGRESS and decide (with the user) between the 8B
   continuation and the 1.7B run, using T3's decision rule.
4. Afterwards: README section "Training" with honest numbers (tokens, hours, PPL vs dense baselines
   of the same size, using the same method as `results/baselines/TABLE.md`).
5. 👤 With public results, apply for more credits (AMD invites members with public projects to
   request more) or for TPU Research Cloud. That's the path toward 14B or 32B.

## Order

T0 now, in parallel with PHASE5 WP1/WP2 (those are mostly CPU work). Then T1's long run, paused
for the PHASE5 WP3 benchmarks via its checkpoints. T2 while T1's run is going. Then T3, then T4.
T5.1 (applying) any time after T0 succeeds. Report to the user after T0, after T1's sanity run,
after T2, after T3's decision experiment, and before anything that costs credits.
