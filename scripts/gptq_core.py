#!/usr/bin/env python3
"""GPTQ core + group-affine pallet quantizer (prototype for MERNIK).

Faithful compact implementation of GPTQ (Frantar et al. 2022) with lazy
block updates: Hessian Cholesky damping, columnwise rounding with error
feedback into not-yet-quantized columns. The pallet here is per-row
group-affine (group_size along input dim) — a stand-in grid to validate
the compensation math; GGUF K-quant pallets plug in via the same
`quantize_block` interface (scales fitted per group on current weights).

Usage (prototype check on one GGUF tensor + Gram dump from patched
llama-imatrix):
  python scripts/gptq_core.py --model M-BF16.gguf --gram blk.0.attn_qkv.weight.gram.f32 \
      --tensor blk.0.attn_qkv.weight [--bits 4] [--group-size 128] [--damp 0.01]
"""
import argparse
import os
import sys

import numpy as np
import torch


def find_params(w_group: torch.Tensor, bits: int):
    """Per-row affine params for one group: w_group (rows, group_size)."""
    maxq = 2 ** bits - 1
    tmp_min = w_group.amin(dim=1)
    tmp_max = w_group.amax(dim=1)
    scale = (tmp_max - tmp_min) / maxq
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    zero = torch.round(-tmp_min / scale)
    return scale, zero


def quantize_with_params(w_group: torch.Tensor, scale, zero, bits: int):
    maxq = 2 ** bits - 1
    q = torch.clamp(torch.round(w_group / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, maxq)
    return (q - zero.unsqueeze(1)) * scale.unsqueeze(1)


def rtn_quantize(W: torch.Tensor, bits: int, group_size: int):
    """Round-to-nearest baseline on the same pallet."""
    rows, cols = W.shape
    Q = torch.empty_like(W)
    for c0 in range(0, cols, group_size):
        c1 = min(c0 + group_size, cols)
        scale, zero = find_params(W[:, c0:c1], bits)
        Q[:, c0:c1] = quantize_with_params(W[:, c0:c1], scale, zero, bits)
    return Q


def gptq_quantize(W_in: torch.Tensor, H: torch.Tensor, bits: int = 4,
                  group_size: int = 128, block_size: int = 128,
                  damp_percent: float = 0.01, act_order: bool = False):
    """GPTQ with lazy block updates. W: (rows, cols), H: (cols, cols) XX^T.

    Returns dequantized Q with the same shape/grid as rtn_quantize.
    act_order permutes columns by diag(H) descending (groups formed in
    permuted order), then unpermutes — quantization grids differ from
    the non-permuted run, as in the reference implementation.
    """
    W = W_in.clone()
    rows, cols = W.shape
    H = H.clone().float()

    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0

    damp = damp_percent * torch.mean(torch.diag(H))
    idx = torch.arange(cols, device=H.device)
    H[idx, idx] += damp

    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)

    for i in range(0, cols, block_size):
        i2 = min(i + block_size, cols)
        width = i2 - i
        W1 = W[:, i:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i:i2, i:i2]

        for j in range(width):
            col = i + j
            if col % group_size == 0:
                scale, zero = find_params(W[:, col:col + group_size], bits)
            w = W1[:, j]
            d = Hinv1[j, j]
            q = quantize_with_params(w.unsqueeze(1), scale, zero, bits).squeeze(1)
            Q1[:, j] = q
            err = (w - q) / d
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
            Err1[:, j] = err

        Q[:, i:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i:i2, i2:]

    if act_order:
        Q = Q[:, invperm]
    return Q


def weighted_rel_err(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    """||(W-Q) X||^2 / ||W X||^2 with H = X X^T (trace form)."""
    D = (W - Q).float()
    num = torch.sum((D @ H) * D).item()
    den = torch.sum((W.float() @ H) * W.float()).item()
    return num / den if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="BF16/F16 GGUF source")
    ap.add_argument("--gram", required=True, help="Gram .f32 dump (d_in x d_in row-major)")
    ap.add_argument("--tensor", required=True, help="GGUF tensor name, e.g. blk.0.attn_qkv.weight")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--act-order", action="store_true")
    args = ap.parse_args()

    from gguf import GGUFReader
    from gguf.quants import dequantize

    r = GGUFReader(args.model)
    t = {x.name: x for x in r.tensors}[args.tensor]
    W = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
    # GGUF numpy layout is (out, in) for 2D tensors; flatten order is
    # ne0-fastest, matching dequantize output ravel.
    W = W.reshape(-1, W.shape[-1]) if W.ndim > 2 else W
    H = np.fromfile(args.gram, dtype=np.float32)
    d_in = W.shape[-1]
    assert H.size == d_in * d_in, f"Gram size {H.size} != {d_in}x{d_in}"
    H = H.reshape(d_in, d_in)

    dev = args.device if torch.cuda.is_available() else "cpu"
    Wt = torch.tensor(W, device=dev)
    Ht = torch.tensor(H, device=dev)
    print(f"{args.tensor}: W{Wt.shape} bits={args.bits} group={args.group_size} "
          f"damp={args.damp} act_order={args.act_order} device={dev}")

    Q_rtn = rtn_quantize(Wt, args.bits, args.group_size)
    Q_gptq = gptq_quantize(Wt, Ht, args.bits, args.group_size,
                           args.block_size, args.damp, args.act_order)

    for name, Q in (("RTN", Q_rtn), ("GPTQ", Q_gptq)):
        wrel = float(torch.mean((Wt - Q) ** 2) / torch.mean(Wt ** 2))
        hrel = weighted_rel_err(Wt, Q, Ht)
        print(f"{name:5s} weight_relMSE={wrel:.5f}  hessian_rel_err={hrel:.5f}")


if __name__ == "__main__":
    main()
