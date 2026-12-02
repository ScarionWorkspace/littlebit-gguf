"""Load a packed LittleBit checkpoint into plain float32 tensors (no LittleBit code involved)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .packing import unpack_signs


@dataclass
class LBPath:
    """One factor chain:  y = ((((x*g) @ V^T) * l) @ U^T) * h"""
    U: torch.Tensor  # [out, r]  ±1 (int8 when loaded from a checkpoint, cast on use)
    V: torch.Tensor  # [r, in]   ±1
    h: torch.Tensor  # [out]     = u1
    l: torch.Tensor  # [r]       = v1 * u2
    g: torch.Tensor  # [in]      = v2
    # raw factors kept for exactness checks (l is a product of two stored vectors)
    v1: torch.Tensor | None = None
    u2: torch.Tensor | None = None

    @property
    def rank(self) -> int:
        return self.V.shape[0]


@dataclass
class LBPackedPath:
    """Like LBPath, but U and V stay LittleBit's packed int32 sign words (load_checkpoint(unpack=False)).

    For the converter: 1 bit per sign instead of 1 byte. Scales are computed exactly as in LBPath.
    """
    U_packed: np.ndarray  # int32 [out, ceil(r/32)]
    V_packed: np.ndarray  # int32 [r, ceil(in/32)]
    r: int
    n_in: int
    n_out: int
    h: torch.Tensor
    l: torch.Tensor
    g: torch.Tensor
    v1: torch.Tensor | None = None
    u2: torch.Tensor | None = None

    @property
    def rank(self) -> int:
        return self.r


@dataclass
class LBLinear:
    main: LBPath | LBPackedPath
    residual: LBPath | LBPackedPath | None = None
    bias: torch.Tensor | None = None

    @property
    def in_features(self) -> int:
        return self.main.n_in if isinstance(self.main, LBPackedPath) else self.main.V.shape[1]

    @property
    def out_features(self) -> int:
        return self.main.n_out if isinstance(self.main, LBPackedPath) else self.main.U.shape[0]

    def dense(self) -> torch.Tensor:
        """Reconstruct W [out, in] (only for tests / debugging)."""
        def one(p: LBPath):
            U, V = p.U.to(p.h.dtype), p.V.to(p.h.dtype)
            return (p.h[:, None] * U) @ (p.l[:, None] * V * p.g[None, :])
        W = one(self.main)
        if self.residual is not None:
            W = W + one(self.residual)
        return W


@dataclass
class Checkpoint:
    config: dict
    lb_config: dict
    dense: dict[str, torch.Tensor] = field(default_factory=dict)   # embeddings, norms, lm_head
    linears: dict[str, LBLinear] = field(default_factory=dict)     # prefix -> factors


_PACKED = re.compile(r"^(.*)\.(U|V|U_R|V_R)_packed$")
_LAYER = re.compile(r"^model\.layers\.(\d+)\.")


def _weight_map(path: Path) -> dict[str, str]:
    """tensor name -> file name (single file or sharded index)."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as fh:
        return {k: "model.safetensors" for k in fh.keys()}


def _open_all(path: Path):
    wm = _weight_map(path)
    for f in sorted(set(wm.values())):
        with safe_open(str(path / f), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                yield k, fh.get_tensor(k)


class _LazyTensors:
    """Read single tensors by name, opening each shard once (nothing is read up front)."""

    def __init__(self, path: Path, keep=lambda k: True):
        self.path = path
        self.map = {k: f for k, f in _weight_map(path).items() if keep(k)}
        self._fh = {}

    def __contains__(self, k):
        return k in self.map

    def keys(self):
        return list(self.map)

    def pop(self, k) -> torch.Tensor:
        f = self.map.pop(k)
        if f not in self._fh:
            self._fh[f] = safe_open(str(self.path / f), framework="pt", device="cpu").__enter__()
        return self._fh[f].get_tensor(k)


def load_checkpoint(path: str | Path, dtype=torch.float32, l_round: torch.dtype | None = None,
                    keep_dense_dtype: bool = False, unpack: bool = True, load_dense: bool = True,
                    n_layers: int | None = None) -> Checkpoint:
    """Load scales as `dtype`, signs as int8.

    keep_dense_dtype: keep embeddings/norms/lm_head in their stored dtype (e.g. BF16) to save
    memory on big models; the model casts them on use (exact, BF16 -> FP32 is lossless).

    l_round: if set (e.g. torch.bfloat16), round l = v1*u2 to that dtype. This emulates
    LittleBit's own loader, which keeps the scales in BF16 so the product is rounded again.
    Default None = exact product of the stored values (what we treat as the reference).

    unpack=False: keep the sign matrices as LittleBit's packed int32 words (LBPackedPath, for the
    converter: 1 bit instead of 1 byte per sign). Scales are computed identically.
    load_dense=False: skip embeddings/norms/lm_head (ck.dense stays empty).
    n_layers: only decoder layers 0..n_layers-1 (other layers' tensors are never read).
    Tensors are read one at a time from the safetensors files, never all at once.
    """
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    lbc_path = path / "littlebit_config.json"
    lb_config = json.loads(lbc_path.read_text()) if lbc_path.exists() else {}

    def keep(k):
        m = _LAYER.match(k)
        return n_layers is None or m is None or int(m.group(1)) < n_layers

    raw = _LazyTensors(path, keep)
    prefixes = sorted({m.group(1) for k in raw.keys() if (m := _PACKED.match(k))})

    ck = Checkpoint(config=config, lb_config=lb_config)
    if n_layers is not None:
        ck.config = dict(config, num_hidden_layers=min(n_layers, config.get("num_hidden_layers", n_layers)))

    def take(name):
        return raw.pop(name)

    def vec(name):
        return take(name).reshape(-1).to(dtype)

    def path_for(prefix, sfx):
        out, r = take(f"{prefix}.U{sfx}_shape").tolist()
        r2, inp = take(f"{prefix}.V{sfx}_shape").tolist()
        assert r == r2, (prefix, r, r2)
        Up, Vp = take(f"{prefix}.U{sfx}_packed").numpy(), take(f"{prefix}.V{sfx}_packed").numpy()
        v1_raw, u2_raw = take(f"{prefix}.v1{sfx}"), take(f"{prefix}.u2{sfx}")
        v1, u2 = v1_raw.reshape(-1).to(dtype), u2_raw.reshape(-1).to(dtype)
        l = v1 * u2
        if l_round is not None:
            l = (v1_raw.float() * u2_raw.float()).to(l_round).reshape(-1).to(dtype)
        h, g = vec(f"{prefix}.u1{sfx}"), vec(f"{prefix}.v2{sfx}")
        if not unpack:
            if Up.shape != (out, (r + 31) // 32) or Vp.shape != (r, (inp + 31) // 32):
                raise ValueError(f"{prefix}{sfx}: packed shapes {Up.shape} {Vp.shape} do not match "
                                 f"out={out} r={r} in={inp}")
            return LBPackedPath(U_packed=Up, V_packed=Vp, r=r, n_in=inp, n_out=out,
                                h=h, l=l, g=g, v1=v1, u2=u2)
        U = torch.from_numpy(unpack_signs(Up, r)).to(torch.int8)
        V = torch.from_numpy(unpack_signs(Vp, inp)).to(torch.int8)
        return LBPath(U=U, V=V, h=h, l=l, g=g, v1=v1, u2=u2)

    for p in prefixes:
        main = path_for(p, "")
        res = path_for(p, "_R") if f"{p}.U_R_packed" in raw else None
        bias = vec(f"{p}.bias") if f"{p}.bias" in raw else None
        for extra in ("_split_dim_final", "_eff_bit_actual", "_eff_bit_target"):
            if f"{p}.{extra}" in raw:
                raw.map.pop(f"{p}.{extra}")
        ck.linears[p] = LBLinear(main=main, residual=res, bias=bias)

    if load_dense:
        for k in raw.keys():
            v = raw.pop(k)
            ck.dense[k] = v if keep_dense_dtype else v.to(dtype)
    return ck
