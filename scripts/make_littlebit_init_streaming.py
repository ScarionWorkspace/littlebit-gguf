#!/usr/bin/env python3
"""Create an *untrained* LittleBit checkpoint one nn.Linear at a time (bounded memory).

Same output as `make_littlebit_init.py` (SVD + optional Joint-ITQ init, 0 QAT steps, packed
on-disk format of a trained LittleBit checkpoint), but it never holds the dense model in RAM:

1. Build the model on the meta device (`from_config`, no weights, no allocation) to get the exact
   module names and their `named_modules()` order, i.e. the order in which LittleBit's
   `patch_inst` converts them (that order defines the RNG stream of `svd_lowrank` and ITQ).
2. For each `nn.Linear` (except lm_head), read only its weight from the dense safetensors,
   put it into a wrapper module under the same qualified name and call LittleBit's own
   `apply_littlebit_patch` on that wrapper. Same name -> same kv_factor match, same state_dict keys.
3. Write one safetensors shard per decoder layer (+ one for embeddings/norms/lm_head) and
   `model.safetensors.index.json`. Shards are written as `.tmp` and renamed, so a killed run
   never leaves a half shard; `--resume` skips shards that already exist.

RNG: by default one global stream (`set_seed(seed)` once, then all linears in model order), like
the old script. `--per-layer-seed` reseeds with `seed + layer` before each layer instead, which
makes every layer independent of the others; `--resume` requires it.

This script does not copy LittleBit code. It imports the LittleBit repository (CC BY-NC 4.0)
from `--littlebit-dir` at run time.

Examples:
    # ranks and size estimate from config.json only (no weights needed)
    python scripts/make_littlebit_init_streaming.py --model ../models/Qwen3-14B \
        --littlebit-dir ../LittleBit --dry-run
    # full init, resumable
    python scripts/make_littlebit_init_streaming.py --model ../models/Qwen3-14B \
        --littlebit-dir ../LittleBit --out ../models/qwen3-14b-lb-init-0.55-noitq \
        --eff-bit 0.55 --use-itq 0 --per-layer-seed --resume
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch

LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
COPY_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "generation_config.json", "special_tokens_map.json"]


# ---------------------------------------------------------------------------------------------
# dense source (lazy, one tensor at a time)

class DenseSource:
    def __init__(self, model_dir: Path):
        from safetensors import safe_open
        self._safe_open = safe_open
        self.dir = model_dir
        index = model_dir / "model.safetensors.index.json"
        if index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as fh:
                self.weight_map = {k: "model.safetensors" for k in fh.keys()}
        self._handles = {}

    def __contains__(self, name):
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        f = self.weight_map[name]
        if f not in self._handles:
            self._handles[f] = self._safe_open(str(self.dir / f), framework="pt", device="cpu").__enter__()
        return self._handles[f].get_tensor(name)

    def close(self):
        """Unmap all shards. Open handles keep every page read so far mapped (counted in RSS)."""
        for h in self._handles.values():
            h.__exit__(None, None, None)
        self._handles.clear()


# ---------------------------------------------------------------------------------------------
# model structure

def build_skeleton(model_dir: Path):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(str(model_dir))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    return config, model


def plan_groups(model):
    """-> (OrderedDict group -> [linear names in named_modules order], dense keys per group).

    group = layer index (int) or "other". Every LittleBit linear must be inside a decoder layer
    (true for Qwen3); anything else would change the conversion order vs. the old script.
    """
    linears = OrderedDict()
    linear_names = set()
    for name, mod in model.named_modules():
        if type(mod) is torch.nn.Linear and "lm_head" not in name:
            m = LAYER_RE.match(name)
            if not m:
                raise NotImplementedError(f"linear outside a decoder layer: {name}")
            linears.setdefault(int(m.group(1)), []).append(name)
            linear_names.add(name)
    dense = {}
    for key in model.state_dict().keys():
        owner = key.rsplit(".", 1)[0]
        if owner in linear_names:
            continue
        m = LAYER_RE.match(key)
        dense.setdefault(int(m.group(1)) if m else "other", []).append(key)
    return linears, dense


def make_linear(weight: torch.Tensor, bias: torch.Tensor | None) -> torch.nn.Linear:
    """nn.Linear without __init__: reset_parameters() would consume RNG."""
    lin = torch.nn.Linear.__new__(torch.nn.Linear)
    torch.nn.Module.__init__(lin)
    lin.out_features, lin.in_features = weight.shape
    lin.weight = torch.nn.Parameter(weight, requires_grad=False)
    lin.bias = torch.nn.Parameter(bias, requires_grad=False) if bias is not None else None
    return lin


def wrap(qualname: str, lin: torch.nn.Module, config) -> torch.nn.Module:
    """Root module in which `lin` sits at `qualname` (for kv pattern match and state_dict keys)."""
    root = torch.nn.Module()
    root.config = config
    parent = root
    parts = qualname.split(".")
    for p in parts[:-1]:
        child = torch.nn.Module()
        parent.add_module(p, child)
        parent = child
    parent.add_module(parts[-1], lin)
    return root


def as_stored(t: torch.Tensor) -> torch.Tensor:
    # like make_littlebit_init.py: trained checkpoints store every FP32 tensor as BF16
    t = t.detach().cpu()
    return (t.to(torch.bfloat16) if t.is_floating_point() and t.dtype == torch.float32 else t).contiguous()


# ---------------------------------------------------------------------------------------------
# dry run: ranks and size estimate

Q1_0_BYTES = 18  # 128 sign bits + fp16 scale per block of 128
QK = 128
BPW = {"Q4_K": 4.5, "Q6_K": 6.5625, "Q2_K": 2.625, "F16": 16.0}


def dry_run(args, config, model, LittleBitLinear):
    rows, lb_bytes, lb_params, lb_bits_lb = OrderedDict(), 0, 0, 0
    residual = bool(args.residual)
    for name, mod in model.named_modules():
        if type(mod) is not torch.nn.Linear or "lm_head" in name:
            continue
        a, b = mod.in_features, mod.out_features
        s = LittleBitLinear._estimate_split_dim(a, b, args.eff_bit, residual)
        if s and re.search(r"\.(k_proj|v_proj)$", name):
            s *= args.kv_factor
        r = LittleBitLinear._finalize_split_dim(s, args.split_dim, args.min_split_dim)
        r_pad = -(-r // QK) * QK
        npath = 2 if residual else 1
        nbytes = npath * (r * (a // QK) * Q1_0_BYTES + b * (r_pad // QK) * Q1_0_BYTES + 4 * a)
        lb_bytes += nbytes
        lb_params += a * b
        lb_bits_lb += LittleBitLinear._compute_eff_bits(a, b, r, residual) * a * b
        key = name.rsplit(".", 1)[-1]
        rows.setdefault(key, (a, b, r, r_pad, LittleBitLinear._compute_eff_bits(a, b, r, residual)))

    d, vocab, nl = config.hidden_size, config.vocab_size, config.num_hidden_layers
    tied = bool(getattr(config, "tie_word_embeddings", False))
    total_params = sum(p.numel() for p in model.parameters())  # shared (tied) tensors count once
    other_params = total_params - lb_params
    norm_params = other_params - vocab * d * (1 if tied else 2)
    hd = getattr(config, "head_dim", None) or d // config.num_attention_heads
    kv4k = 2 * nl * config.num_key_value_heads * hd * 4096 * 2

    gib = 1024 ** 3
    print(f"model: {args.model}  arch={config.architectures}  layers={nl} hidden={d} "
          f"ffn={config.intermediate_size} heads={config.num_attention_heads}/{config.num_key_value_heads} "
          f"head_dim={hd} vocab={vocab} tied={tied}")
    print(f"LittleBit: eff_bit={args.eff_bit} residual={residual} kv_factor={args.kv_factor}")
    print(f"{'proj':<10}{'in':>7}{'out':>7}{'rank':>6}{'r_pad':>6}{'LB bpw':>8}")
    for k, (a, b, r, rp, e) in rows.items():
        print(f"{k:<10}{a:>7}{b:>7}{r:>6}{rp:>6}{e:>8.4f}")
    print(f"linear params: {lb_params/1e9:.3f} B   LittleBit budget {lb_bits_lb/lb_params:.4f} bpw")
    print(f"GGUF LittleBit tensors: {lb_bytes/gib:.3f} GiB ({lb_bytes*8/lb_params:.3f} bpw)")
    emb, head = vocab * d * BPW["Q4_K"] / 8, (0 if tied else vocab * d * BPW["Q6_K"] / 8)
    norms = norm_params * 4
    total = lb_bytes + emb + head + norms
    print(f"+ embeddings Q4_K {emb/gib:.3f} GiB, lm_head Q6_K {head/gib:.3f} GiB, norms F32 "
          f"{norms/2**20:.1f} MiB  => ~{total/gib:.2f} GiB ({total/2**20:.0f} MiB, without tokenizer/metadata)"
          + ("  [tied: lm_head not counted]" if tied else ""))
    print(f"KV cache F16 at 4k ctx: {kv4k/gib:.2f} GiB   BF16 dense download: {total_params*2/1e9:.1f} GB "
          f"({total_params/1e9:.2f} B params)")


# ---------------------------------------------------------------------------------------------

def write_shard(path: Path, tensors: dict):
    from safetensors.torch import save_file
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model dir (dense); --dry-run needs only config.json")
    ap.add_argument("--littlebit-dir", required=True, help="checkout of SamsungLabs/LittleBit")
    ap.add_argument("--out")
    ap.add_argument("--eff-bit", type=float, default=0.55)
    ap.add_argument("--residual", type=int, default=1)
    ap.add_argument("--use-itq", type=int, default=1)
    ap.add_argument("--itq-n-iter", type=int, default=50)
    ap.add_argument("--kv-factor", type=float, default=1.0)
    ap.add_argument("--split-dim", type=int, default=1024)
    ap.add_argument("--min-split-dim", type=int, default=8)
    ap.add_argument("--quant-func", default="SmoothSign")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-layer-seed", action="store_true",
                    help="reseed with seed+layer before each layer (needed for --resume)")
    ap.add_argument("--resume", action="store_true", help="skip shards that already exist")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads")
    ap.add_argument("--max-layers", type=int, help="stop after N decoder layers (timing runs)")
    ap.add_argument("--dry-run", action="store_true", help="print ranks and size estimate, write nothing")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(args.littlebit_dir).resolve()))
    # LittleBit (CC BY-NC 4.0); utils first, importing modules first hits a circular import
    from quantization.utils import apply_littlebit_patch  # noqa: E402
    from quantization.modules import LittleBitLinear  # noqa: E402
    from transformers import set_seed

    model_dir = Path(args.model)
    config, skel = build_skeleton(model_dir)
    if args.dry_run:
        dry_run(args, config, skel, LittleBitLinear)
        return
    if not args.out:
        ap.error("--out is required unless --dry-run")
    if args.resume and not args.per_layer_seed:
        ap.error("--resume needs --per-layer-seed (a global RNG stream cannot be resumed)")

    linears, dense = plan_groups(skel)
    layers = sorted(linears)
    n_shards = len(layers) + 1
    shard_name = {g: f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
                  for i, g in enumerate(["other"] + layers)}
    tied = bool(getattr(config, "tie_word_embeddings", False))
    src = DenseSource(model_dir)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.glob("model-*.safetensors")):
        sys.exit(f"{out} already has shards; use --resume or an empty directory")

    quant_params = {
        "quant_func": args.quant_func, "eff_bit": args.eff_bit, "split_dim": args.split_dim,
        "residual": bool(args.residual), "kv_factor": args.kv_factor,
        "min_split_dim": args.min_split_dim, "quant_mod": "LittleBitLinear",
        "use_itq": bool(args.use_itq), "itq_n_iter": args.itq_n_iter,
    }
    (out / "littlebit_config.json").write_text(json.dumps(quant_params, indent=2))
    cfg = json.loads((model_dir / "config.json").read_text())
    cfg.update(quant_params)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in COPY_FILES:
        if (model_dir / f).exists():
            shutil.copy(model_dir / f, out / f)

    qargs = argparse.Namespace(
        quant_func=args.quant_func, quant_mod="LittleBitLinear", residual=bool(args.residual),
        split_dim=args.split_dim, eff_bit=args.eff_bit, kv_factor=args.kv_factor,
        min_split_dim=args.min_split_dim, use_itq=bool(args.use_itq), itq_n_iter=args.itq_n_iter,
        model_id=args.model,
    )

    def dense_tensors(group):
        t = {}
        for k in dense.get(group, []):
            if k == "lm_head.weight" and tied:
                continue  # tied to embed_tokens; safetensors refuses shared storage (old script pops it)
            if k not in src:
                raise KeyError(f"{k} missing in {model_dir}")
            v = src.get(k)
            t[k] = (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
        return t

    # embeddings, final norm, lm_head: no RNG involved
    p = out / shard_name["other"]
    if not (args.resume and p.exists()):
        write_shard(p, dense_tensors("other"))
        src.close()

    if not args.per_layer_seed:
        set_seed(args.seed)  # after the meta skeleton, right before the first conversion
    ranks = set()
    todo = layers if args.max_layers is None else layers[:args.max_layers]
    t_start, n_done = time.time(), 0
    for li in todo:
        p = out / shard_name[li]
        if args.resume and p.exists():
            print(f"layer {li}: exists, skipped", flush=True)
            continue
        if args.per_layer_seed:
            set_seed(args.seed + li)
        t0 = time.time()
        tensors = dense_tensors(li)
        with torch.no_grad():
            for name in linears[li]:
                w = src.get(f"{name}.weight").to(torch.bfloat16)
                b = src.get(f"{name}.bias").to(torch.bfloat16) if f"{name}.bias" in src else None
                root = wrap(name, make_linear(w, b), config)
                apply_littlebit_patch(root, qargs, do_train=True)
                for k, v in root.state_dict().items():
                    tensors[k] = as_stored(v)
                ranks.add(int(root.get_submodule(name).split_dim_used))
                del root, w, b
        write_shard(p, tensors)
        src.close()  # keeps peak RSS at one layer's worth of mapped source pages
        n_done += 1
        dt = time.time() - t0
        rem = len([x for x in todo if x > li])
        eta = (time.time() - t_start) / n_done * rem
        print(f"layer {li + 1}/{len(layers)}: {dt / 60:.2f} min, ETA {eta / 60:.1f} min", flush=True)

    if args.max_layers is not None and args.max_layers < len(layers):
        print(f"stopped after {args.max_layers} layers (--max-layers); no index written")
        return

    weight_map, total = {}, 0
    for g, f in shard_name.items():
        from safetensors import safe_open
        with safe_open(str(out / f), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                weight_map[k] = f
                if k.endswith("_split_dim_final"):
                    ranks.add(int(fh.get_tensor(k)))
        total += (out / f).stat().st_size
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    print(f"saved {len(weight_map)} tensors in {n_shards} shards to {out}; ranks used: {sorted(ranks)}")


if __name__ == "__main__":
    main()
