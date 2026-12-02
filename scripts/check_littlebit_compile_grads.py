"""Check that little-bit's compiled LittleBit factors still pass gradients to the sign latents U, V.

On torch 2.11 (ROCm 7.2.4) torch.compile drops the backward of the custom SmoothSign autograd
function, so U and V get zero gradient and only the scales train (T1, docs/PROGRESS.md).
Compares one LittleBitLinear (3072x1024, r=194): GPU compiled vs GPU eager vs CPU eager.
Imports the little-bit package at run time; run from its checkout:

    cd ../little-bit && ../.venv-rocm-t1/bin/python ../wt-training/scripts/check_littlebit_compile_grads.py
"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from littlebit import layer as L  # noqa: E402

torch.manual_seed(0)
lin = torch.nn.Linear(1024, 3072, bias=False)
lin.weight.data.normal_(0, 0.02)
lb = L.LittleBitLinear(lin.cuda(), 194, init="itq").cuda()
x = torch.randn(4, 512, 1024, device="cuda")
gy = torch.randn(4, 512, 3072, device="cuda")


def run(mod, xx, g, compiled):
    L._compile_ok = compiled
    mod.zero_grad(set_to_none=True)
    xx = xx.clone().requires_grad_(True)
    y = mod(xx)
    (y * g).sum().backward()
    grads = {n: p.grad.detach().double().cpu() for n, p in mod.named_parameters() if p.grad is not None}
    grads["x"] = xx.grad.detach().double().cpu()
    return y.detach().double().cpu(), grads


y_e, g_e = run(lb, x, gy, False)
y_c, g_c = run(lb, x, gy, True)
lb_cpu = lb.cpu()
y_p, g_p = run(lb_cpu, x.cpu(), gy.cpu(), False)


def cmp(name, ya, ga, yb, gb):
    print(f"{name}: y rel err {((ya - yb).norm() / yb.norm()).item():.2e}")
    for n in gb:
        if n not in ga:
            print(f"   {n:28s} MISSING grad")
            continue
        e = ((ga[n] - gb[n]).norm() / gb[n].norm().clamp_min(1e-30)).item()
        print(f"   {n:28s} rel err {e:.2e}   |g| {gb[n].norm().item():.3e} vs {ga[n].norm().item():.3e}")


cmp("GPU compiled vs GPU eager", y_c, g_c, y_e, g_e)
cmp("GPU eager vs CPU eager", y_e, g_e, y_p, g_p)
