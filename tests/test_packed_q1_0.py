"""packed_to_q1_0 (LittleBit int32 words -> Q1_0, no unpacking) must give exactly the bytes of the
converter's q1_0_raw(unpack_signs(...)) path it replaces."""
import numpy as np
import pytest
import torch

from convert_littlebit_to_gguf import QK1_0, pad_to, q1_0_raw
from littlebit_ref.packing import pack_signs, packed_to_q1_0, unpack_signs

HIDDEN = [1024, 4096, 5120, 12288, 17408, 25600]           # V rows: ncols = in, row_len = in
RANKS = [120, 168, 192, 208, 216, 544, 680, 824, 848, 1064, 1152]  # U rows: ncols = r, row_len = r_pad
ODD = [1, 7, 8, 31, 32, 33, 100, 127, 128, 129, 255]


def scales(rng, rows):
    s = rng.standard_normal(rows) * np.exp(rng.uniform(-12, 2, rows))
    s[::7] = 1e-9    # underflows in fp16 -> +0
    s[1::7] = -1e-9  # -> -0 (sign must be kept)
    s[2::7] = 3e-6   # subnormal in fp16
    s[3::11] = 0.0
    return torch.from_numpy(s)  # float64, like the converter's scales


def packed(rng, rows, ncols, garbage_padding):
    signs = np.where(rng.random((rows, ncols)) < 0.5, -1, 1)
    p = pack_signs(signs)
    if garbage_padding and ncols % 32:
        # LittleBit stores padding as +1 (bit 0); also accept anything there
        mask = np.int64(~((1 << (ncols % 32)) - 1) & 0xFFFFFFFF)
        junk = rng.integers(0, 2**32, rows, dtype=np.int64) & mask
        last = p[:, -1].astype(np.int64) & 0xFFFFFFFF
        p[:, -1] = (last | junk).astype(np.uint32).view(np.int32)
    return p


@pytest.mark.parametrize("garbage", [False, True])
@pytest.mark.parametrize("ncols,row_len", [(n, n) for n in HIDDEN]
                         + [(r, pad_to(r, QK1_0)) for r in RANKS + ODD]
                         + [(100, 384), (5120, 5248)])
def test_packed_equals_unpacked(ncols, row_len, garbage):
    rng = np.random.default_rng(ncols * 31 + row_len + garbage)
    rows = 37
    p = packed(rng, rows, ncols, garbage)
    s = scales(rng, rows)
    ref = q1_0_raw(torch.from_numpy(unpack_signs(p, ncols)), s, row_len)
    got = packed_to_q1_0(p, ncols, s, row_len)
    assert got.dtype == ref.dtype == np.uint8
    assert got.shape == ref.shape == (rows, row_len // QK1_0 * 18)
    assert np.array_equal(got, ref)


def test_float32_scales_and_numpy_input():
    rng = np.random.default_rng(0)
    p = packed(rng, 5, 680, False)
    s = scales(rng, 5).to(torch.float32)
    ref = q1_0_raw(torch.from_numpy(unpack_signs(p, 680)), s, 768)
    assert np.array_equal(packed_to_q1_0(p, 680, s, 768), ref)
    assert np.array_equal(packed_to_q1_0(p, 680, s.numpy(), 768), ref)


@pytest.mark.parametrize("ncols,row_len,words", [(680, 640, 22), (680, 700, 22), (680, 768, 21)])
def test_rejects_bad_shapes(ncols, row_len, words):
    with pytest.raises(ValueError):
        packed_to_q1_0(np.zeros((2, words), np.int32), ncols, np.ones(2), row_len)
