"""Binary wire format ("TSFILT01") packer/unpacker shared by ARM64, C, SIMD-C, and Python."""

from __future__ import annotations

import pathlib
import struct

import numpy as np

TSFILT_MAGIC = 0x3130544C49465354  # b"TSFILT01" little-endian

FILTER_HP = 0
FILTER_HAMILTON = 1
FILTER_BK = 2
FILTER_CF = 3

FILTER_NAMES = {
    FILTER_HP: "hp",
    FILTER_HAMILTON: "hamilton",
    FILTER_BK: "bk",
    FILTER_CF: "cf",
}


def write_tsfilter_input(
    path: pathlib.Path,
    Y: np.ndarray,
    filter_type: int,
    *,
    lam: float = 1600.0,
    p_low: float = 6.0,
    p_high: float = 32.0,
    h: int = 8,
    p: int = 4,
    K: int = 12,
    drift: bool = True,
) -> pathlib.Path:
    """Serialize batch matrix Y (N, T) and filter parameters into TSFILT01 binary format.

    Header (64 bytes, little-endian):
      0:  uint64 magic       = 0x3130544C49465354 ("TSFILT01")
      8:  uint64 filter_type = 0 (HP), 1 (Hamilton), 2 (BK), 3 (CF)
      16: uint64 N           = number of series
      24: uint64 T           = length per series
      32: double param_f0    = HP lambda | BK/CF p_low
      40: double param_f1    = BK/CF p_high
      48: uint64 param_u0    = Hamilton h | BK K | CF drift (0/1)
      56: uint64 param_u1    = Hamilton p
    Payload:
      N * T IEEE-754 float64 values in row-major order Y[s * T + t].
    """
    arr = np.ascontiguousarray(Y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    N, T = arr.shape

    if filter_type == FILTER_HP:
        f0, f1, u0, u1 = float(lam), 0.0, 0, 0
    elif filter_type == FILTER_HAMILTON:
        f0, f1, u0, u1 = 0.0, 0.0, int(h), int(p)
    elif filter_type == FILTER_BK:
        f0, f1, u0, u1 = float(p_low), float(p_high), int(K), 0
    elif filter_type == FILTER_CF:
        f0, f1, u0, u1 = float(p_low), float(p_high), (1 if drift else 0), 0
    else:
        raise ValueError(f"Unsupported filter_type={filter_type}")

    hdr = struct.pack("<4Q2d2Q", TSFILT_MAGIC, filter_type, N, T, f0, f1, u0, u1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + arr.tobytes())
    return path


def read_tsfilter_output(path: pathlib.Path) -> dict:
    """Read TSFILT01 output binary containing cycle[N, T] and trend[N, T]."""
    raw = path.read_bytes()
    if len(raw) < 48:
        raise ValueError(f"Truncated output file ({len(raw)} bytes): {path}")
    magic, filter_type, N, T, compute_ns, valid_obs = struct.unpack_from("<6Q", raw, 0)
    if magic != TSFILT_MAGIC:
        raise ValueError(f"Invalid output magic: {magic:#x}")
    expected = 48 + 2 * N * T * 8
    if len(raw) != expected:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype=np.float64, offset=48)
    nt = N * T
    cycle = arr[:nt].reshape(N, T).copy()
    trend = arr[nt : 2 * nt].reshape(N, T).copy()
    return {
        "filter_type": int(filter_type),
        "filter_name": FILTER_NAMES.get(int(filter_type), "unknown"),
        "N": int(N),
        "T": int(T),
        "compute_ns": int(compute_ns),
        "valid_obs": int(valid_obs),
        "cycle": cycle,
        "trend": trend,
    }
