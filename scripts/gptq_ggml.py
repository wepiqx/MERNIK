#!/usr/bin/env python3
"""Block-granularity GPTQ for arbitrary 256-block GGUF types (IQ2_XXS,
IQ3_S, IQ2_S, IQ1_M, ...) using llama.cpp's own quantizer via ctypes
(`ggml_quantize_chunk`), so IQ codebook types need no Python packer port.

Adapted from the block-GPTQ algorithm in zephel01/Abyss
`tools/maya_quant/gptq.py` (MIT License, Copyright (c) 2026 zephel01 and
the Abyss contributors / Peasant Smith and the Project Maya contributors /
Niko1221 and the Strata contributors): walk 256-column superblocks, quantize
each with ggml using per-column importance from the inverse-Hessian block,
push rounding error into future columns through the Cholesky factor.
Single-matrix version (no expert batching/pool).
"""
from pathlib import Path
import ctypes

import numpy as np
import torch

BLOCK = 256
LIB_PATH = str((Path.home() / 'llama.cpp/build/bin/libggml-base.so'))


class _Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64),
                ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
                ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


class Codec:
    """ggml quantizer/dequantizer for one type via libggml-base ctypes."""

    def __init__(self, lib, t: int):
        self.lib, self.t = lib, t
        lib.ggml_quantize_init(t)
        lib.ggml_get_type_traits.restype = ctypes.POINTER(_Traits)
        lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        tr = lib.ggml_get_type_traits(t).contents
        self.to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
        self.bpb = int(lib.ggml_row_size(t, BLOCK))  # bytes per 256-block

    def quantize(self, src: np.ndarray, imat: np.ndarray) -> np.ndarray:
        """src float32 [rows, 256], imat float32 [256] -> uint8 [rows, bpb]"""
        rows = src.shape[0]
        dst = np.empty((rows, self.bpb), dtype=np.uint8)
        self.lib.ggml_quantize_chunk(self.t, src.ctypes.data, dst.ctypes.data, 0, rows, BLOCK,
                                     imat.ctypes.data)
        return dst

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        rows = q.shape[0]
        y = np.empty((rows, BLOCK), dtype=np.float32)
        self.to_float(q.ctypes.data, y.ctypes.data, rows * BLOCK)
        return y


def load_lib(path=LIB_PATH):
    lib = ctypes.CDLL(path)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    return lib


def block_gptq(W: torch.Tensor, H: torch.Tensor, codec: Codec, damp: float = 0.1):
    """W (rows, cols) fp32, H (cols, cols) -> (packed uint8 (rows, cols/256*bpb), dequantized W)."""
    W = W.clone().float()
    H = H.clone().float()
    rows, cols = W.shape
    assert cols % BLOCK == 0
    dev = W.device
    dg = H.diagonal().clone()
    m = dg.mean()
    m = m if float(m) > 0 else torch.ones_like(m)
    dead = dg <= 0
    idx = torch.arange(cols, device=dev)
    H[idx, idx] += torch.where(dead, m, torch.zeros_like(dg)) + damp * m
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    del L, H
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv
    out = np.empty((rows, cols // BLOCK * codec.bpb), dtype=np.uint8)
    Q = torch.empty_like(W)
    Ib = torch.eye(BLOCK, device=dev)
    for b0 in range(0, cols, BLOCK):
        b1 = b0 + BLOCK
        Uss = U[b0:b1, b0:b1]
        Uinv = torch.linalg.solve_triangular(Uss, Ib, upper=True)
        imp = Uinv.square().sum(-1).clamp(min=1e-20)
        imp = imp / imp.mean()
        Wb = np.ascontiguousarray(W[:, b0:b1].cpu().numpy())
        q = codec.quantize(Wb, np.ascontiguousarray(imp.cpu().numpy()).astype(np.float32))
        k0 = b0 // BLOCK * codec.bpb
        out[:, k0:k0 + codec.bpb] = q
        Qb = torch.from_numpy(codec.dequantize(q)).to(dev)
        Q[:, b0:b1] = Qb
        if b1 < cols:
            Err = torch.linalg.solve_triangular(Uss, W[:, b0:b1] - Qb, upper=True, left=False)
            W[:, b1:] -= Err @ U[b0:b1, b1:]
    return out, Q


def rtn_ggml(W: torch.Tensor, H: torch.Tensor, codec: Codec):
    """Plain ggml RTN with imatrix = diag(H) per block (llama-quantize style)."""
    rows, cols = W.shape
    out = np.empty((rows, cols // BLOCK * codec.bpb), dtype=np.uint8)
    Q = torch.empty_like(W)
    dg = H.diagonal().cpu().numpy().astype(np.float32)
    for b0 in range(0, cols, BLOCK):
        Wb = np.ascontiguousarray(W[:, b0:b0 + BLOCK].cpu().numpy())
        im = np.ascontiguousarray(dg[b0:b0 + BLOCK])
        q = codec.quantize(Wb, im)
        out[:, b0 // BLOCK * codec.bpb:(b0 // BLOCK + 1) * codec.bpb] = q
        Q[:, b0:b0 + BLOCK] = torch.from_numpy(codec.dequantize(q)).to(W.device)
    return out, Q
