#!/usr/bin/env python3
"""Native Q4_K GPTQ spike for Zaya expert tensors.

Implements Q4_K superblock scale fitting (mirrors ggml
quantize_row_q4_K_ref / make_qkx2_quants, without imatrix quant_weights),
a GPTQ loop that quantizes directly onto the Q4_K grid (superblock 256
along input, 8 subblocks of 32), and a packer producing exact ggml
block_q4_K bytes (144 B/block). Spike compares, per expert slice:
baseline payload (llama.cpp RTN+imatrix), custom RTN Q4_K, FP-GPTQ
(group-128) requantized to Q4_K, and native Q4_K GPTQ — all by Hessian
relative error against the slice Gram.
"""
from pathlib import Path
import argparse
import gc
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gptq_core import gptq_quantize, weighted_rel_err

QK = 256
SUB = 32
NSUB = 8


def fit_q4k_params(Wb: torch.Tensor):
    """Wb (rows,256) -> dict(eff_scale, eff_dm (rows,8), ls, lm, d, dmin)."""
    R = Wb.shape[0]
    X = Wb.view(R, NSUB, SUB)
    weights = torch.sqrt(torch.mean(X * X, dim=-1, keepdim=True)) + X.abs()
    min_c = torch.clamp(X.amin(dim=-1), max=0)
    rng = X.amax(dim=-1) - min_c
    zero = rng == 0
    safe_rng = torch.where(zero, torch.ones_like(rng), rng)
    sum_w = weights.sum(dim=-1)
    sum_x = (weights * X).sum(dim=-1)

    def codes_for(iscale):
        return torch.clamp(torch.round(iscale.unsqueeze(-1) * (X - min_c.unsqueeze(-1))), 0, 15)

    init_scale = safe_rng / 15.0
    L0 = codes_for(15.0 / safe_rng)
    diff = init_scale.unsqueeze(-1) * L0 + min_c.unsqueeze(-1) - X
    best_err = (weights * diff * diff).sum(dim=-1)
    best_scale = init_scale.clone()
    best_min = min_c.clone()

    for is_ in range(21):
        iscale = (14.0 + 0.1 * is_) / safe_rng
        L = codes_for(iscale)
        sum_l = (weights * L).sum(dim=-1)
        sum_l2 = (weights * L * L).sum(dim=-1)
        sum_xl = (weights * L * X).sum(dim=-1)
        D = sum_w * sum_l2 - sum_l * sum_l
        valid = D > 0
        Ds = torch.where(valid, D, torch.ones_like(D))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / Ds
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / Ds
        neg = this_min <= 0
        sl2s = torch.where(sum_l2 > 0, sum_l2, torch.ones_like(sum_l2))
        this_scale_eff = torch.where(neg, this_scale, sum_xl / sl2s)
        this_min_eff = torch.where(neg, this_min, torch.zeros_like(this_min))
        diff = this_scale_eff.unsqueeze(-1) * L + this_min_eff.unsqueeze(-1) - X
        err = (weights * diff * diff).sum(dim=-1)
        better = valid & (err < best_err) & ~zero
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, this_scale_eff, best_scale)
        best_min = torch.where(better, this_min_eff, best_min)

    mins_pos = torch.clamp(-best_min, min=0)
    scales = torch.where(zero, torch.zeros_like(best_scale), best_scale)
    mins_pos = torch.where(zero, torch.zeros_like(mins_pos), mins_pos)
    max_scale = scales.amax(dim=-1)
    max_min = mins_pos.amax(dim=-1)
    ls = torch.where(max_scale.unsqueeze(-1) > 0,
                     torch.round(scales * 63.0 / torch.where(max_scale.unsqueeze(-1) > 0, max_scale.unsqueeze(-1), torch.ones_like(max_scale.unsqueeze(-1)))),
                     torch.zeros_like(scales)).clamp(0, 63).long()
    lm = torch.where(max_min.unsqueeze(-1) > 0,
                     torch.round(mins_pos * 63.0 / torch.where(max_min.unsqueeze(-1) > 0, max_min.unsqueeze(-1), torch.ones_like(max_min.unsqueeze(-1)))),
                     torch.zeros_like(mins_pos)).clamp(0, 63).long()
    d = (max_scale / 63.0).half().float()
    dmin = (max_min / 63.0).half().float()
    return {
        "eff_scale": d.unsqueeze(-1) * ls.float(),
        "eff_dm": dmin.unsqueeze(-1) * lm.float(),
        "ls": ls, "lm": lm, "d": d, "dmin": dmin,
    }


def quantize_block_with_params(Wb: torch.Tensor, p):
    R = Wb.shape[0]
    X = Wb.view(R, NSUB, SUB)
    eff = p["eff_scale"]
    dm = p["eff_dm"]
    codes = torch.where(eff.unsqueeze(-1) > 0,
                          torch.clamp(torch.round((X + dm.unsqueeze(-1)) / torch.where(eff.unsqueeze(-1) > 0, eff.unsqueeze(-1), torch.ones_like(eff.unsqueeze(-1)))), 0, 15),
                          torch.zeros_like(X))
    deq = (eff.unsqueeze(-1) * codes - dm.unsqueeze(-1)).view(R, QK)
    return deq, codes.view(R, QK).to(torch.uint8)


def rtn_q4k(W: torch.Tensor):
    rows, cols = W.shape
    assert cols % QK == 0
    Q = torch.empty_like(W)
    codes_all = torch.empty((rows, cols), dtype=torch.uint8, device=W.device)
    params = []
    for c0 in range(0, cols, QK):
        p = fit_q4k_params(W[:, c0:c0 + QK])
        deq, codes = quantize_block_with_params(W[:, c0:c0 + QK], p)
        Q[:, c0:c0 + QK] = deq
        codes_all[:, c0:c0 + QK] = codes
        params.append(p)
    return Q, codes_all, params


def gptq_q4k(W_in: torch.Tensor, H_in: torch.Tensor, damp_percent: float = 0.01, block_size: int = QK):
    """GPTQ directly on the Q4_K grid. Superblock params fitted at block
    entry from current (error-fed) weights, fixed within the superblock."""
    W = W_in.clone()
    H = H_in.clone().float()
    rows, cols = W.shape
    assert cols % QK == 0 and block_size % QK == 0
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0
    damp = damp_percent * torch.mean(torch.diag(H))
    idx = torch.arange(cols, device=H.device)
    H[idx, idx] += damp
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    codes_all = torch.empty((rows, cols), dtype=torch.uint8, device=W.device)
    params = []
    for i in range(0, cols, block_size):
        i2 = min(i + block_size, cols)
        W1 = W[:, i:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i:i2, i:i2]
        # one superblock per lazy block when block_size == QK (spike default)
        for s0 in range(0, i2 - i, QK):
            p = fit_q4k_params(W1[:, s0:s0 + QK])
            params.append(p)
            eff = p["eff_scale"]
            dm = p["eff_dm"]
            for j in range(s0, min(s0 + QK, i2 - i)):
                col = i + j
                sub = (j - s0) // SUB
                w = W1[:, j]
                d = Hinv1[j, j]
                e = eff[:, sub]
                m = dm[:, sub]
                code = torch.where(e > 0, torch.clamp(torch.round((w + m) / torch.where(e > 0, e, torch.ones_like(e))), 0, 15), torch.zeros_like(w))
                q = e * code - m
                Q1[:, j] = q
                codes_all[:, col] = code.to(torch.uint8)
                err = (w - q) / d
                W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
                Err1[:, j] = err
        Q[:, i:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i:i2, i2:]
    return Q, codes_all, params


def pack_q4k(codes: np.ndarray, ls: np.ndarray, lm: np.ndarray,
             d: np.ndarray, dmin: np.ndarray) -> bytes:
    """codes (rows,cols) uint8; ls/lm (rows,nb,8); d/dmin (rows,nb) fp16-rounded floats."""
    R, cols = codes.shape
    ls = ls.astype(np.uint8)
    lm = lm.astype(np.uint8)
    NB = cols // QK
    q = codes.reshape(R, NB, 4, 64)
    qs = (q[..., :32] | (q[..., 32:] << 4)).reshape(R, NB, 128).astype(np.uint8)
    scales = np.zeros((R, NB, 12), dtype=np.uint8)
    for j in range(NSUB):
        if j < 4:
            scales[..., j] = ls[..., j]
            scales[..., j + 4] = lm[..., j]
        else:
            scales[..., j + 4] = (ls[..., j] & 0xF) | ((lm[..., j] & 0xF) << 4)
            scales[..., j - 4] |= (ls[..., j] >> 4) << 6
            scales[..., j] |= (lm[..., j] >> 4) << 6
    blocks = np.zeros((R, NB, 144), dtype=np.uint8)
    blocks[..., 0:2] = d.astype("<f2").view(np.uint8).reshape(R, NB, 2)
    blocks[..., 2:4] = dmin.astype("<f2").view(np.uint8).reshape(R, NB, 2)
    blocks[..., 4:16] = scales
    blocks[..., 16:] = qs
    return blocks.tobytes()


def params_to_arrays(params, rows):
    NB = len(params)
    ls = np.stack([p["ls"].cpu().numpy() for p in params], axis=1)
    lm = np.stack([p["lm"].cpu().numpy() for p in params], axis=1)
    d = np.stack([p["d"].cpu().numpy() for p in params], axis=1)
    dmin = np.stack([p["dmin"].cpu().numpy() for p in params], axis=1)
    return ls, lm, d, dmin


def load_expert_manifests(gram_dir):
    manifest = {}
    for root, _dirs, files in os.walk(gram_dir):
        if "manifest.txt" not in files:
            continue
        with open(os.path.join(root, "manifest.txt")) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 3:
                    manifest[parts[0]] = (int(parts[1]), int(parts[2]),
                                          os.path.join(root, parts[0] + ".gram.f32"))
    groups = {}
    for key, val in manifest.items():
        m = re.match(r"^(.*)\.exp(\d+)$", key)
        if m:
            groups.setdefault(m.group(1), {})[int(m.group(2))] = val
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--baseline")
    ap.add_argument("--gram-dir")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slices", nargs="+", default=[
        "blk.0.ffn_gate_up_exps.weight:0",
        "blk.0.ffn_down_exps.weight:0",
        "blk.10.ffn_gate_up_exps.weight:5",
        "blk.20.ffn_down_exps.weight:11",
    ], help="tensor:expert specs; expert clamped to available grams")
    args = ap.parse_args()

    data_root = os.environ.get("MERNIK_DATA_ROOT")
    if (not args.source or not args.baseline or not args.gram_dir) and not data_root:
        ap.error("set MERNIK_DATA_ROOT or pass --source, --baseline and --gram-dir")
    if data_root:
        data_root = Path(data_root)
    args.source = args.source or str(data_root / "Downloads/Zaya1.5-8B-Diffusion-bf16.gguf")
    args.baseline = args.baseline or str(data_root / "assets/models/Zaya1.5-8B-Diffusion-MERNIK-Gnom-v531-5200.gguf")
    args.gram_dir = args.gram_dir or str(data_root / "assets/models/zaya-gnom-work/gram-zayaq8-full")

    from gguf import GGUFReader
    from gguf.quants import dequantize, GGMLQuantizationType as GQ
    from gguf.quants import Q4_K

    dev = args.device if torch.cuda.is_available() else "cpu"
    groups = load_expert_manifests(args.gram_dir)
    rs = GGUFReader(args.source)
    Ts = {t.name: t for t in rs.tensors}
    rb = GGUFReader(args.baseline)
    Tb = {t.name: t for t in rb.tensors}

    # group slices by tensor to load each source tensor once
    by_tensor = {}
    for spec in args.slices:
        name, ex = spec.rsplit(":", 1)
        by_tensor.setdefault(name, []).append(int(ex))

    for name, experts in by_tensor.items():
        t = Ts[name]
        Wfull = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
        tb = Tb[name]
        assert int(tb.tensor_type) == int(GQ.Q4_K), f"{name} baseline type {int(tb.tensor_type)} != Q4_K"
        Qbase_full = np.asarray(dequantize(tb.data, tb.tensor_type), dtype=np.float32)
        avail = groups.get(name, {})
        for ex in experts:
            if ex not in avail:
                ex = sorted(avail)[0]
            d_in, tokens, path = avail[ex]
            H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            W = torch.tensor(Wfull[ex], device=dev)
            Ht = torch.tensor(H, device=dev)
            Qb = torch.tensor(Qbase_full[ex], device=dev)
            print(f"\n{name} expert={ex} tokens={tokens} W{tuple(W.shape)}")

            def rel(Q):
                return weighted_rel_err(W, Q, Ht)

            print(f"  baseline payload : hess={rel(Qb):.6f}")
            Qr, codes_r, params_r = rtn_q4k(W)
            print(f"  custom RTN Q4_K  : hess={rel(Qr):.6f}")
            Qfp = gptq_quantize(W, Ht, 4, 128, 128, args.damp)
            Qfpq, _, _ = rtn_q4k(Qfp)
            print(f"  FP-GPTQ -> Q4_K  : hess={rel(Qfpq):.6f}")
            Qn, codes_n, params_n = gptq_q4k(W, Ht, args.damp)
            print(f"  native Q4_K GPTQ : hess={rel(Qn):.6f}")
            # pack native codes and verify byte round-trip via gguf dequantizer
            ls, lm, d, dmin = params_to_arrays(params_n, W.shape[0])
            packed = pack_q4k(codes_n.cpu().numpy(), ls, lm, d, dmin)
            blocks = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 144)
            deq = Q4_K.dequantize_blocks(blocks).reshape(W.shape[0], -1)
            rt_err = float(np.max(np.abs(deq - Qn.cpu().numpy())))
            print(f"  pack round-trip max|err| = {rt_err:.3e}")
            assert rt_err < 1e-5, "Q4_K packer mismatch vs gguf dequantizer"
            del W, Ht, Qb, Qr, Qfp, Qfpq, Qn
            torch.cuda.empty_cache()
        del Wfull, Qbase_full
        gc.collect()


def slice_weights(t, ex, rows, cols):
    """float32 (rows, cols) for one expert slice (ex=None -> whole 2D tensor).

    Uses memmap slice views + per-slice block dequantization instead of
    materializing the full 3D tensor (512 MB float32 for Zaya experts).
    Verified byte-identical against full-tensor dequantize.
    """
    if ex is None:
        from gguf.quants import dequantize
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
    tt = int(t.tensor_type)
    raw = np.asarray(t.data[ex])
    if tt == 30:  # BF16
        import ml_dtypes
        return raw.view(ml_dtypes.bfloat16).astype(np.float32).reshape(rows, cols)
    if tt == 1:  # F16
        return raw.view(np.float16).astype(np.float32).reshape(rows, cols)
    if tt == 12:  # Q4_K
        from gguf.quants import Q4_K
        return Q4_K.dequantize_blocks(raw.reshape(-1, 144)).reshape(rows, cols)
    if tt == 14:  # Q6_K
        from gguf.quants import Q6_K
        return Q6_K.dequantize_blocks(raw.reshape(-1, 210)).reshape(rows, cols)
    from gguf.quants import dequantize
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)[ex]


GGML_BLOCK_TYPES = {8, 13, 16, 17, 18, 19, 21, 22, 23, 29}  # Q8_0, Q5_K, IQ lattice
_GGML_CODECS = {}


def _codec(tt):
    if "lib" not in _GGML_CODECS:
        from gptq_ggml import load_lib
        _GGML_CODECS["lib"] = load_lib()
    if tt not in _GGML_CODECS:
        from gptq_ggml import Codec
        _GGML_CODECS[tt] = Codec(_GGML_CODECS["lib"], tt)
    return _GGML_CODECS[tt]


def compensate_slice(Wt, Ht, tt: int, damp: float):
    """GPTQ one 2D slice on its target grid -> (packed bytes, dequantized Q)."""
    if tt == 12:  # Q4_K (per-column GPTQ)
        Qn, codes, params = gptq_q4k(Wt, Ht, damp)
        ls, lm, d, dmin = params_to_arrays(params, Wt.shape[0])
        return pack_q4k(codes.cpu().numpy(), ls, lm, d, dmin), Qn
    if tt == 14:  # Q6_K (per-column GPTQ)
        from gptq_q6k import gptq_q6k, pack_q6k, params_to_arrays_q6k
        Qn, codes, params = gptq_q6k(Wt, Ht, damp)
        sc, d = params_to_arrays_q6k(params)
        return pack_q6k(codes.cpu().numpy(), sc, d), Qn
    from gptq_ggml import block_gptq
    packed_arr, Qn = block_gptq(Wt, Ht, _codec(tt), damp)
    return packed_arr.tobytes(), Qn


def slice_bytes_for(tt: int, rows: int, cols: int) -> int:
    if tt in GGML_BLOCK_TYPES:
        return rows * (cols // 256) * _codec(tt).bpb
    return rows * (cols // 256) * (210 if tt == 14 else 144)


if __name__ == "__main__":
    main()
