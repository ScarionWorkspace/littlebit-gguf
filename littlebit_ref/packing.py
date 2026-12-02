"""Bit layout of LittleBit's packed sign matrices.

Derived from the on-disk format (see docs/ANALYSIS.md 1.3), independently implemented:
  * int32 words, row-major, ``words_per_row = ceil(ncols / 32)``
  * bit j of word w (LSB first) holds column ``32*w + j``
  * bit 1 means -1, bit 0 means +1; padding columns are +1 (bit 0)
"""
import numpy as np


def unpack_signs(packed: np.ndarray, ncols: int) -> np.ndarray:
    """int32 [rows, words] -> float32 ±1 [rows, ncols]."""
    packed = np.ascontiguousarray(packed)
    if packed.ndim != 2:
        raise ValueError(f"expected 2D packed tensor, got shape {packed.shape}")
    rows, words = packed.shape
    if words != (ncols + 31) // 32:
        raise ValueError(f"{words} words per row do not match ncols={ncols}")
    as_bytes = packed.astype("<i4", copy=False).view(np.uint8).reshape(rows, words * 4)
    bits = np.unpackbits(as_bytes, axis=1, bitorder="little")[:, :ncols]
    return (1.0 - 2.0 * bits).astype(np.float32)


QK1_0 = 128  # ggml block size of Q1_0: fp16 d + 128 sign bits (18 bytes)


def packed_to_q1_0(packed: np.ndarray, ncols: int, scales, row_len: int) -> np.ndarray:
    """LittleBit int32 sign words [rows, ceil(ncols/32)] -> raw Q1_0 rows [rows, row_len/128*18].

    Same bytes as ``q1_0_raw(unpack_signs(packed, ncols), scales, row_len)`` in the converter,
    without the 1-byte-per-sign intermediate: Q1_0 sets the bit for +d (LittleBit sets it for -1),
    so the bytes are inverted; then LittleBit's padding bits (columns >= ncols, stored as +1) and
    the rank padding up to row_len are cleared. Every block of row i gets d = fp16(scales[i]),
    sign kept (a value that underflows stays a signed zero, as with numpy.astype(float16)).
    """
    packed = np.ascontiguousarray(packed)
    if packed.ndim != 2:
        raise ValueError(f"expected 2D packed tensor, got shape {packed.shape}")
    rows, words = packed.shape
    if words != (ncols + 31) // 32:
        raise ValueError(f"{words} words per row do not match ncols={ncols}")
    if row_len % QK1_0 or row_len < ncols:
        raise ValueError(f"row_len={row_len} must be a multiple of {QK1_0} and >= ncols={ncols}")
    src = packed.astype("<i4", copy=False).view(np.uint8).reshape(rows, words * 4)
    qs = np.zeros((rows, row_len // 8), dtype=np.uint8)  # words*32 <= row_len always holds
    np.invert(src, out=qs[:, :words * 4])
    full, rem = divmod(ncols, 8)
    if rem:
        qs[:, full] &= np.uint8((1 << rem) - 1)
        full += 1
    qs[:, full:] = 0
    qs = qs.reshape(rows, row_len // QK1_0, QK1_0 // 8)
    s = scales.numpy() if hasattr(scales, "numpy") else np.asarray(scales)
    d = s.reshape(-1).astype(np.float16).view(np.uint8).reshape(rows, 1, 2)
    d = np.broadcast_to(d, (rows, row_len // QK1_0, 2))
    return np.ascontiguousarray(np.concatenate([d, qs], axis=-1).reshape(rows, -1))


def pack_signs(signs: np.ndarray) -> np.ndarray:
    """float/int ±1 [rows, ncols] -> int32 [rows, ceil(ncols/32)] (inverse of unpack_signs).

    Zero is treated as +1, matching ``sign(0) := +1`` in LittleBit.
    """
    signs = np.asarray(signs)
    rows, ncols = signs.shape
    words = (ncols + 31) // 32
    bits = np.zeros((rows, words * 32), dtype=np.uint8)
    bits[:, :ncols] = signs < 0
    as_bytes = np.packbits(bits, axis=1, bitorder="little")
    return as_bytes.view("<i4").reshape(rows, words).astype(np.int32)
