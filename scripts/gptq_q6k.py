#!/usr/bin/env python3
"""Q6_K GPTQ support: scale fitting mirroring ggml make_qx_quants(16, 32)
+ quantize_row_q6_K_ref packing layout, GPTQ loop on the Q6_K grid
(16 subblocks of 16 per 256 superblock, signed codes -32..31)."""
import numpy as np
import torch

QK = 256
SUB = 16
NSUB = 16


def fit_q6k_params(Wb: torch.Tensor):
    """Wb (rows,256) -> dict(eff_scale (rows,16), sc int8 (rows,16), d (rows,))."""
    R = Wb.shape[0]
    X = Wb.view(R, NSUB, SUB)
    w = X * X
    # signed element of max abs per subblock
    idx = torch.argmax(torch.abs(X), dim=-1, keepdim=True)
    max_elem = torch.gather(X, -1, idx).squeeze(-1)
    zero = max_elem == 0
    safe_max = torch.where(zero, torch.ones_like(max_elem), max_elem)

    def eval_try(iscale):
        L = torch.clamp(torch.round(iscale.unsqueeze(-1) * X), -32, 31)
        sumlx = (w * X * L).sum(dim=-1)
        suml2 = (w * L * L).sum(dim=-1)
        scale = sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2))
        return scale, sumlx, suml2

    iscale0 = -32.0 / safe_max
    best_scale, sumlx, suml2 = eval_try(iscale0)
    best_score = best_scale * sumlx
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        iscale = -(32.0 + 0.1 * is_) / safe_max
        scale, slx, sl2 = eval_try(iscale)
        better = (sl2 > 0) & (scale * slx > best_score) & ~zero
        best_scale = torch.where(better, scale, best_scale)
        best_score = torch.where(better, scale * slx, best_score)

    scales = torch.where(zero, torch.zeros_like(best_scale), best_scale)
    abs_scales = torch.abs(scales)
    max_abs, amax_idx = torch.max(abs_scales, dim=-1)
    max_scale = torch.gather(scales, -1, amax_idx.unsqueeze(-1)).squeeze(-1)
    has = max_abs > 0
    iscale = torch.where(has, -128.0 / torch.where(has, max_scale, torch.ones_like(max_scale)),
                          torch.zeros_like(max_scale))
    d = torch.where(has, 1.0 / torch.where(iscale != 0, iscale, torch.ones_like(iscale)),
                    torch.zeros_like(max_scale))
    d = d.half().float()
    sc = torch.clamp(torch.round(iscale.unsqueeze(-1) * scales), -128, 127)
    sc = torch.where(has.unsqueeze(-1), sc, torch.zeros_like(sc))
    eff = d.unsqueeze(-1) * sc
    return {"eff_scale": eff, "sc": sc.to(torch.int8), "d": d}


def quantize_block_q6k(Wb: torch.Tensor, p):
    R = Wb.shape[0]
    X = Wb.view(R, NSUB, SUB)
    eff = p["eff_scale"]
    codes = torch.where(eff.unsqueeze(-1) != 0,
                          torch.clamp(torch.round(X / torch.where(eff.unsqueeze(-1) != 0, eff.unsqueeze(-1), torch.ones_like(eff.unsqueeze(-1)))), -32, 31),
                          torch.zeros_like(X))
    deq = (eff.unsqueeze(-1) * codes).view(R, QK)
    return deq, (codes + 32).view(R, QK).to(torch.uint8)


def rtn_q6k(W: torch.Tensor):
    rows, cols = W.shape
    assert cols % QK == 0
    Q = torch.empty_like(W)
    codes_all = torch.empty((rows, cols), dtype=torch.uint8, device=W.device)
    params = []
    for c0 in range(0, cols, QK):
        p = fit_q6k_params(W[:, c0:c0 + QK])
        deq, codes = quantize_block_q6k(W[:, c0:c0 + QK], p)
        Q[:, c0:c0 + QK] = deq
        codes_all[:, c0:c0 + QK] = codes
        params.append(p)
    return Q, codes_all, params


def gptq_q6k(W_in: torch.Tensor, H_in: torch.Tensor, damp_percent: float = 0.1, block_size: int = QK):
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
        for s0 in range(0, i2 - i, QK):
            p = fit_q6k_params(W1[:, s0:s0 + QK])
            params.append(p)
            eff = p["eff_scale"]
            for j in range(s0, min(s0 + QK, i2 - i)):
                col = i + j
                sub = (j - s0) // SUB
                w = W1[:, j]
                d = Hinv1[j, j]
                e = eff[:, sub]
                code = torch.where(e != 0, torch.clamp(torch.round(w / torch.where(e != 0, e, torch.ones_like(e))), -32, 31), torch.zeros_like(w))
                q = e * code
                Q1[:, j] = q
                codes_all[:, col] = (code + 32).to(torch.uint8)
                err = (w - q) / d
                W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
                Err1[:, j] = err
        Q[:, i:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i:i2, i2:]
    return Q, codes_all, params


def pack_q6k(codes_u: np.ndarray, sc: np.ndarray, d: np.ndarray) -> bytes:
    """codes_u (rows,cols) uint8 in [0,63]; sc (rows,nb,16) int8; d (rows,nb) fp16-rounded floats."""
    R, cols = codes_u.shape
    NB = cols // QK
    c = codes_u.reshape(R, NB, 2, 128)
    c0 = c[..., 0:32]
    c1 = c[..., 32:64]
    c2 = c[..., 64:96]
    c3 = c[..., 96:128]
    ql0 = (c0 & 0xF) | ((c2 & 0xF) << 4)
    ql1 = (c1 & 0xF) | ((c3 & 0xF) << 4)
    qh = (c0 >> 4) | ((c1 >> 4) << 2) | ((c2 >> 4) << 4) | ((c3 >> 4) << 6)
    ql = np.concatenate([ql0, ql1], axis=-1).astype(np.uint8)          # (R,NB,... ) last dim 64 interleaved below
    # layout per half: [ql0(32) | ql1(32)] then qh(32); halves sequential
    ql = ql.reshape(R, NB, 128)
    qh = qh.reshape(R, NB, 64)
    blocks = np.zeros((R, NB, 210), dtype=np.uint8)
    blocks[..., 0:128] = ql
    blocks[..., 128:192] = qh
    blocks[..., 192:208] = sc.astype(np.int8).view(np.uint8)
    blocks[..., 208:210] = d.astype("<f2").view(np.uint8).reshape(R, NB, 2)
    return blocks.tobytes()


def params_to_arrays_q6k(params):
    sc = np.stack([p["sc"].cpu().numpy() for p in params], axis=1)
    d = np.stack([p["d"].cpu().numpy() for p in params], axis=1)
    return sc, d
