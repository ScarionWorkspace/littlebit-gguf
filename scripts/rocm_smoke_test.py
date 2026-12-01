#!/usr/bin/env python3
"""T0 smoke test: is PyTorch training on ROCm under WSL2 usable? (docs/TRAINING_PLAN.md, T0)

Checks, in this order, and writes everything to one JSON (rewritten after every stage and every
30 s during the loop, so a hang or a driver reset still leaves the numbers measured so far):

1. device: name, gfx arch, torch / HIP versions, free VRAM
2. bf16 matmul 8192x8192: achieved TFLOPS
3. torch.svd_lowrank on 5120x25600 (FP32) with q=1152, as in LittleBit's init for Qwen3-32B
4. one training step of HF Qwen3-0.6B in bf16 with gradient checkpointing and AdamW:
   loss, peak memory, step time
5. a loop of training steps (default 30 min) to catch WSL hangs or driver resets. It cycles over
   a fixed set of WikiText-2 train batches, so the loss of each full cycle is comparable with the
   first: it has to stay finite and go down.

A watchdog thread marks the run as stalled if no step finishes for --stall-s seconds, writes the
JSON and exits with code 3 (the GPU call itself may never return in that case).

usage: .venv-rocm/bin/python scripts/rocm_smoke_test.py --model ../models/Qwen3-0.6B \
           --data ../datasets/wikitext2-train.txt --out results/training/rocm_smoke.json
"""
import argparse
import json
import math
import os
import platform
import threading
import time
from pathlib import Path

import torch

R: dict = {"status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
OUT: Path
_last_progress = time.monotonic()
_lock = threading.Lock()


def save():
    with _lock:
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(R, indent=1))
        tmp.replace(OUT)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gib(b):
    return round(b / 2**30, 3)


def device_info():
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {
        "device": torch.cuda.get_device_name(0),
        "gcn_arch": getattr(p, "gcnArchName", None),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "python": platform.python_version(),
        "free_vram_gib": gib(free),
        "total_vram_gib": gib(total),
        "env_HSA_ENABLE_DXG_DETECTION": os.environ.get("HSA_ENABLE_DXG_DETECTION"),
    }


def bench_matmul(n=8192, iters=20):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / iters
    del a, b
    return {"n": n, "iters": iters, "ms_per_matmul": round(dt * 1e3, 3), "tflops": round(2 * n**3 / dt / 1e12, 2)}


def bench_svd(m=5120, n=25600, q=1152):
    torch.manual_seed(0)
    A = torch.randn(m, n, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    U, S, V = torch.svd_lowrank(A, q=q)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    ok = bool(torch.isfinite(S).all()) and U.shape == (m, q) and V.shape == (n, q)
    out = {"shape": [m, n], "q": q, "seconds": round(dt, 3), "peak_mem_gib": gib(torch.cuda.max_memory_allocated()),
           "finite_and_shapes_ok": ok, "s_max": float(S[0]), "s_min": float(S[-1])}
    del A, U, S, V
    torch.cuda.empty_cache()
    return out


def make_batches(tok, data_path, n_batches, batch, seqlen):
    text = Path(data_path).read_text(encoding="utf-8")
    ids = tok(text, return_tensors="pt").input_ids[0]
    need = n_batches * batch * seqlen
    if ids.numel() < need:
        raise SystemExit(f"{data_path}: {ids.numel()} tokens, need {need}")
    return list(ids[:need].view(n_batches, batch, seqlen))


def watchdog(stall_s):
    while True:
        time.sleep(10)
        if R.get("status") != "running":
            return
        idle = time.monotonic() - _last_progress
        if idle > stall_s:
            R["status"] = "stalled"
            R["stall_seconds"] = round(idle)
            log(f"STALL: no progress for {idle:.0f} s, exiting")
            save()
            os._exit(3)


def main():
    global OUT, _last_progress
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="plain-text training data (WikiText-2 train)")
    ap.add_argument("--out", default="results/training/rocm_smoke.json")
    ap.add_argument("--loop-minutes", type=float, default=30)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--n-batches", type=int, default=16, help="fixed batches the loop cycles over")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--stall-s", type=float, default=300)
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    R["args"] = vars(args)

    threading.Thread(target=watchdog, args=(args.stall_s,), daemon=True).start()

    log("1/5 device")
    if not torch.cuda.is_available():
        R["status"] = "failed: torch.cuda.is_available() is False"
        save()
        raise SystemExit(R["status"])
    R["device"] = device_info()
    log(R["device"])
    save()
    _last_progress = time.monotonic()

    log("2/5 bf16 matmul")
    R["matmul_bf16"] = bench_matmul()
    log(R["matmul_bf16"])
    save()
    _last_progress = time.monotonic()

    log("3/5 svd_lowrank")
    R["svd_lowrank"] = bench_svd()
    log(R["svd_lowrank"])
    save()
    _last_progress = time.monotonic()

    log("4/5 training step (Qwen3-0.6B, bf16, gradient checkpointing, AdamW)")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    R["device"]["transformers"] = transformers.__version__
    tok = AutoTokenizer.from_pretrained(args.model)
    batches = make_batches(tok, args.data, args.n_batches, args.batch, args.seqlen)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def step(x):
        x = x.cuda(non_blocking=True)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()  # synchronizes

    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    loss0 = step(batches[0])
    dt0 = time.perf_counter() - t
    R["train_step"] = {"loss": round(loss0, 4), "step_seconds_first": round(dt0, 3),
                       "peak_mem_gib": gib(torch.cuda.max_memory_allocated()),
                       "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
                       "tokens_per_step": args.batch * args.seqlen}
    t = time.perf_counter()
    loss1 = step(batches[1])
    R["train_step"]["step_seconds_warm"] = round(time.perf_counter() - t, 3)
    R["train_step"]["tokens_per_second_warm"] = round(args.batch * args.seqlen / R["train_step"]["step_seconds_warm"])
    log(R["train_step"])
    save()
    _last_progress = time.monotonic()

    log(f"5/5 loop for {args.loop_minutes} min over {args.n_batches} fixed batches")
    losses, step_times = [loss0, loss1], []
    cycle_means = []
    t_end = time.monotonic() + args.loop_minutes * 60
    last_save = time.monotonic()
    i = 2
    finite = math.isfinite(loss0) and math.isfinite(loss1)
    while time.monotonic() < t_end:
        t = time.perf_counter()
        loss = step(batches[i % args.n_batches])
        step_times.append(time.perf_counter() - t)
        _last_progress = time.monotonic()
        losses.append(loss)
        finite &= math.isfinite(loss)
        i += 1
        if i % args.n_batches == 0:
            cycle_means.append(sum(losses[-args.n_batches:]) / args.n_batches)
        if time.monotonic() - last_save > 30 or not finite:
            st = sorted(step_times)
            R["loop"] = {
                "steps": len(losses), "elapsed_min": round(args.loop_minutes - (t_end - time.monotonic()) / 60, 2),
                "finite": finite, "cycle_mean_loss": [round(c, 4) for c in cycle_means],
                "step_s_median": round(st[len(st) // 2], 3), "step_s_max": round(st[-1], 3),
                "peak_mem_gib": gib(torch.cuda.max_memory_allocated()),
            }
            save()
            last_save = time.monotonic()
            log(f"step {len(losses)} loss {loss:.4f} cycles {len(cycle_means)} "
                f"last cycle {cycle_means[-1] if cycle_means else float('nan'):.4f}")
            if not finite:
                break

    st = sorted(step_times)
    R["loop"] = {
        "steps": len(losses), "minutes": args.loop_minutes, "finite": finite,
        "loss_first_cycle": round(sum(losses[:args.n_batches]) / args.n_batches, 4),
        "cycle_mean_loss": [round(c, 4) for c in cycle_means],
        "step_s_median": round(st[len(st) // 2], 3), "step_s_max": round(st[-1], 3),
        "tokens_per_second_median": round(args.batch * args.seqlen / st[len(st) // 2]),
        "peak_mem_gib": gib(torch.cuda.max_memory_allocated()),
    }
    decreasing = len(cycle_means) >= 2 and cycle_means[-1] < cycle_means[0]
    R["acceptance"] = {"no_hang": True, "loss_finite": finite, "loss_decreases": decreasing}
    R["status"] = "passed" if finite and decreasing else "failed"
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    log(f"done: {R['status']} {R['acceptance']}")


if __name__ == "__main__":
    main()
