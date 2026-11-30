#!/usr/bin/env python3
"""Compare two LittleBit checkpoints tensor by tensor (single file or sharded index).

Reports missing/extra keys, shape/dtype mismatches and the first tensors whose values differ
(`torch.equal`). Exit code 0 only if both have the same keys and every tensor is equal.

    python scripts/compare_checkpoints.py ../models/qwen3-0.6b-lb-init-0.55 \
        ../models/qwen3-0.6b-lb-init-0.55-stream
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from littlebit_ref.checkpoint import _open_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--show", type=int, default=5, help="how many differing tensors to list")
    args = ap.parse_args()

    a = dict(_open_all(args.a))
    keys_a, keys_b, diff, n_equal = set(a), set(), [], 0
    for k, tb in _open_all(args.b):
        keys_b.add(k)
        ta = a.pop(k, None)
        if ta is None:
            continue
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            diff.append(f"{k}: shape/dtype {tuple(ta.shape)} {ta.dtype} vs {tuple(tb.shape)} {tb.dtype}")
        elif not torch.equal(ta, tb):
            if ta.is_floating_point():
                d = (ta.float() - tb.float()).abs().max().item()
                diff.append(f"{k}: values differ, max abs {d:.3e}")
            else:
                diff.append(f"{k}: values differ ({(ta != tb).sum().item()} of {ta.numel()} elements)")
        else:
            n_equal += 1

    missing, extra = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    print(f"A: {len(keys_a)} tensors  B: {len(keys_b)} tensors  equal: {n_equal}  differing: {len(diff)}")
    for name, ks in (("only in A", missing), ("only in B", extra)):
        if ks:
            print(f"{name} ({len(ks)}): {ks[:10]}{' ...' if len(ks) > 10 else ''}")
    for line in diff[:args.show]:
        print("  " + line)
    if len(diff) > args.show:
        print(f"  ... {len(diff) - args.show} more")
    ok = not missing and not extra and not diff
    print("IDENTICAL" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
