#!/usr/bin/env python3
"""Build per-tensor feature matrix for Gnom training (deterministic).

    build_features.py --model M.gguf --imatrix I.gguf --out gnom/features/<m>.npz
                      [--ssim-table models/ssim_table.npz] [--n-layers N]
                      [--labels labels.jsonl] [--schema v51|v52|v53|v54]

Output .npz: X (n_tensors x width, RAW), names, feature_version,
feature_names, timp_mean/std, logN_median for per-model standardization.

Schemas:
  v51  30 cols: 6 type one-hot + layer + logN + timp_mean + timp_max + frag
       + econc + 4 weight stats + imp_min + imp_sum + 8 family flags
       + 3 MoE context + is_other.
  v52  38 cols: v51 + 8 within-tensor expert/router dispersion columns.
  v53  34 cols: v51 + 4 layer/tensor-relative columns.
  v54  36 cols: v53 + is_token_embd + is_output indicators. In v53 the
       embedding/head tensors are indistinguishable (zero type one-hot,
       zero timp) although their measured drop damages can differ by
       30x; the indicators let the net price them separately.

--ssim-table is DEAD (2026-10-16): 4/4 structural metrics rank together and
orthogonal to KLD/PPL — kept only to reproduce archival features byte-for-byte.
"""
import argparse
import ctypes
import gc
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ml_dtypes  # noqa: F401  (bfloat16 decode)
from gguf import GGUFReader
from llama_inspect import read_model
from imatrix_reader import read_imatrix, build_importance_table
from tinynet import (FEATURE_NAMES, FEATURE_NAMES_V51, FEATURE_NAMES_V53,
                     FEATURE_NAMES_V54, append_layer_relative, featurize,
                     tensor_flags)
from constants import EMBD_PIN_TYPES, get_tensor_type


def load_ssim(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        z = np.load(path, allow_pickle=False)
        return {n: float(np.ravel(z[n])[0]) for n in z.files}  # Q4_K first
    except Exception:
        return {}


def _w_view(t):
    """Reader tensor -> typed array view, or None if not decodable.
    gguf yields F16/F32/F64 natively; BF16 arrives as raw uint8 bytes
    (rows x bytes) and must be byte-viewed, never cast."""
    arr = t.data
    if arr.dtype in (np.float16, np.float32, np.float64):
        return arr
    if arr.dtype == np.uint8 and arr.ndim >= 1 and arr.shape[-1] % 2 == 0:
        try:
            return arr.view(ml_dtypes.bfloat16)
        except Exception:
            return None
    return None


def _find_expert_axis(shape, n_experts):
    if n_experts <= 0:
        return None
    axes = [i for i, s in enumerate(shape) if int(s) == int(n_experts)]
    return axes[-1] if axes else None


def _expert_summary(norms):
    """5 dispersion scalars for one expert/router tensor's per-expert norms."""
    norms = np.asarray(norms, dtype=np.float64)
    n = int(norms.size)
    total = float(norms.sum())
    if n < 2 or total <= 0.0:
        return [0.0, 0.0, 1.0 if n == 1 else 0.0, 0.0,
                1.0 if n == 1 else 0.0]
    p = norms / total
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(n))
    mean = total / n
    cv = float(norms.std() / (mean + 1e-12))
    top1 = float(norms.max() / (total + 1e-12))
    srt = np.sort(norms)
    gini = float((2.0 * np.arange(1, n + 1, dtype=np.float64) - n - 1.0)
                 .dot(srt) / (n * total + 1e-12))
    max_mean = float(norms.max() / (mean + 1e-12))
    return [cv, ent, top1, gini, max_mean]


def w_stats_stream(arr, n_experts=0, chunk_elems=1 << 20):
    """Weight stats in bounded RAM; also per-expert norms for MoE tensors.

    Returns (ws, ms): ws = 4 weight-stat columns exactly as featurize; ms =
    5 expert-dispersion scalars or None. The expert axis is only searched
    when n_experts > 0, so dense tensors pay no extra cost.

    Blocks are capped by element count (not rows): a 1024-row block of a
    248320-wide embedding is 2 GB as float64, and repeated large temporaries
    grew RSS past 11 GB (glibc arena retention) until OOM on Qwen3.5-9B.
    Stats are order-independent sums, so flat 1M-element blocks are exact
    (up to fp summation order) for the dense path; the expert path keeps
    row-block slicing but caps rows by the same element budget.
    """
    exp_axis = _find_expert_axis(arr.shape, n_experts)
    exp_ssq = np.zeros(int(n_experts), dtype=np.float64) \
        if exp_axis is not None else None
    m1 = m2 = m3 = m4 = amax = asum = 0.0
    nn = 0

    def _accum(blk32):
        nonlocal m1, m2, m3, m4, amax, asum, nn
        blk = blk32.astype(np.float64, copy=False).ravel()
        blk2 = blk * blk
        m1 += float(blk.sum(dtype=np.float64))
        m2 += float(blk2.sum(dtype=np.float64))
        m3 += float((blk2 * blk).sum(dtype=np.float64))
        m4 += float((blk2 * blk2).sum(dtype=np.float64))
        a = np.abs(blk)
        am = float(a.max()) if a.size else 0.0
        if am > amax:
            amax = am
        asum += float(a.sum(dtype=np.float64))
        nn += blk.size

    if exp_ssq is not None and arr.ndim > 1:
        rows = arr.shape[0]
        per_row = int(np.prod(arr.shape[1:])) or 1
        step = max(1, int(chunk_elems) // per_row)
        for i in range(0, rows, step):
            blk_raw = np.asarray(arr[i:i + step], dtype=np.float64)
            if exp_axis == 0:
                s = blk_raw * blk_raw
                s = s.sum(axis=tuple(range(1, blk_raw.ndim)))
                exp_ssq[i:i + len(s)] += s
            else:
                axes = tuple(j for j in range(blk_raw.ndim) if j != exp_axis)
                exp_ssq += (blk_raw * blk_raw).sum(axis=axes)
            _accum(blk_raw.astype(np.float32, copy=False))
            del blk_raw
    else:
        flat = arr.ravel()
        for i in range(0, flat.size, int(chunk_elems)):
            _accum(np.asarray(flat[i:i + int(chunk_elems)],
                               dtype=np.float32))
    if nn == 0:
        return None
    mean = m1 / nn
    var = max(m2 / nn - mean * mean, 0.0)
    std = var ** 0.5
    m4c = m4 / nn - 4.0 * mean * (m3 / nn) + 6.0 * mean * mean * (m2 / nn) \
        - 3.0 * mean ** 4
    kurt = m4c / (var * var + 1e-12) - 3.0
    mxm = amax / (asum / nn + 1e-12)
    thr = 6.0 * (std + 1e-12)
    cnt = 0
    if exp_ssq is not None and arr.ndim > 1:
        rows = arr.shape[0]
        per_row = int(np.prod(arr.shape[1:])) or 1
        step = max(1, int(chunk_elems) // per_row)
        for i in range(0, rows, step):
            blk = np.asarray(arr[i:i + step], dtype=np.float32)
            cnt += int(np.count_nonzero(np.abs(blk) > thr))
            del blk
    else:
        flat = arr.ravel()
        for i in range(0, flat.size, int(chunk_elems)):
            blk = np.asarray(flat[i:i + int(chunk_elems)], dtype=np.float32)
            cnt += int(np.count_nonzero(np.abs(blk) > thr))
            del blk
    outl = cnt / nn
    ws = (float(np.log10(std + 1e-12)),
          float(np.clip(kurt, -2, 50)) / 10.0,
          float(np.log10(mxm + 1)), float(outl))
    ms = _expert_summary(np.sqrt(exp_ssq)) if exp_ssq is not None else None
    return ws, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ssim-table", default=None)
    ap.add_argument("--n-layers", type=int, default=0,
                    help="0 = estimate from tensor names")
    ap.add_argument("--labels", default=None,
                    help="jsonl damage file: unit tensors the imatrix does "
                         "not cover (MoE/SSM/MLA) still get feature rows")
    ap.add_argument("--schema", choices=["v51", "v52", "v53", "v54"],
                    default="v52",
                    help="v52 appends 8 within-tensor expert/router "
                         "dispersion columns; v51 reproduces the old width; "
                         "v53 = v51 + 4 layer-relative columns; "
                         "v54 = v53 + is_token_embd/is_output indicators")
    args = ap.parse_args()

    model = read_model(args.model)
    im = read_imatrix(args.imatrix)
    table = build_importance_table(im, model)
    ssim = load_ssim(args.ssim_table)

    if args.labels:
        lab_t = set()
        with open(args.labels) as f:
            for line in f:
                d = json.loads(line)
                if d.get("unit") == "BASELINE":
                    continue
                lab_t.update(d.get("tensors", []))
        missing = sorted(lab_t - set(table.keys()))
        for tname in missing:
            tinfo = model.get("tensors", {}).get(tname, {})
            table[tname] = {
                "importance_mean": 0.0,
                "importance_max": 0.0,
                "importance_min": 0.0,
                "importance_sum": 0.0,
                "n_elements": int(tinfo.get("n_elements", 0)),
                "type": tname,
            }
        print(f"  +{len(missing)} label tensors absent from the imatrix "
              f"→ zero-importance rows (table now {len(table)})", flush=True)

    # Embedding/head tensors have no imatrix stats (lookup is not a matmul);
    # give them zero-importance rows so weight stats are computed anyway.
    _embd_added = 0
    for tname, tinfo in model.get("tensors", {}).items():
        if tname not in table and get_tensor_type(tname) in EMBD_PIN_TYPES:
            table[tname] = {
                "importance_mean": 0.0,
                "importance_max": 0.0,
                "importance_min": 0.0,
                "importance_sum": 0.0,
                "n_elements": int(tinfo.get("n_elements", 0)),
                "type": tname,
            }
            _embd_added += 1
    if _embd_added:
        print(f"  +{_embd_added} embd tensors absent from the imatrix "
              f"→ zero-importance rows (table now {len(table)})", flush=True)

    reader = GGUFReader(args.model)
    wmap = {t.name: t for t in reader.tensors}

    names = sorted(table.keys())
    arch = model.get("architecture", "")
    meta = model.get("meta", {})
    feat = model.get("features", {})
    if args.n_layers <= 0:
        n_layers = int(feat.get("n_layers", 0) or 0)
    else:
        n_layers = args.n_layers
    if n_layers <= 0:
        layers = [int(n.split(".")[1]) for n in names
                  if n.startswith("blk.") and n.split(".")[1].isdigit()]
        n_layers = max(layers) + 1 if layers else 28
    n_experts = int(meta.get(f"{arch}.expert_count", 0) or 0)
    active_experts = int(meta.get(f"{arch}.expert_used_count", 0) or 0)
    hidden = int(meta.get(f"{arch}.embedding_length", 0) or 0)
    expert_ffn = int(feat.get("moe_intermediate_size", 0) or 0)

    X, kept = [], []
    for idx, n in enumerate(names):
        info = table[n]
        frag = 1.0 - ssim.get(n, 1.0)
        tm0 = info.get("importance_mean", 0.0)
        tx0 = info.get("importance_max", 0.0)
        tmn = info.get("importance_min", 0.0)
        tsm = info.get("importance_sum", 0.0)
        econc = tx0 / (tm0 + 1e-12)
        flags = tensor_flags(n, n_layers)
        ne = n_experts
        if ne <= 0 and "_exps" in n.lower():
            shp = model.get("tensors", {}).get(n, {}).get("shape", [])
            nz = [int(x) for x in shp if int(x) > 1]
            if nz:
                ne = nz[-1]
        want_ms = args.schema == "v52" and (flags["is_expert"]
                                            or flags["is_router"])
        ws, ms = None, None
        if n in wmap:
            try:
                v = _w_view(wmap[n])
                if v is not None and v.size:
                    res = w_stats_stream(v, n_experts=ne if want_ms else 0)
                    if res is not None:
                        ws, ms = res
            except Exception:
                ws, ms = None, None
        if args.schema == "v52":
            ms5 = ms if ms is not None else [0.0] * 5
            if flags["is_expert"]:
                moe_stats = ms5 + [0.0, 0.0, 0.0]
            elif flags["is_router"]:
                moe_stats = [0.0] * 5 + (ms5[:3] if ms is not None
                                         else [0.0, 0.0, 0.0])
            else:
                moe_stats = [0.0] * 8
        else:
            moe_stats = None
        base_schema = "v51" if args.schema in ("v53", "v54") else args.schema
        row = featurize(n, info.get("n_elements", 0), tm0, tx0,
                        frag=frag, econc=econc, n_layers=n_layers, wstats=ws,
                        imp_min=tmn, imp_sum=tsm, n_experts=ne,
                        active_experts=active_experts, hidden=hidden,
                        expert_ffn=expert_ffn, moe_stats=moe_stats,
                        schema=base_schema)
        X.append(row)
        kept.append(n)
        if (idx + 1) % 32 == 0 or idx + 1 == len(names):
            print(f"  [{idx + 1}/{len(names)}] {n}", flush=True)
            gc.collect()
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
    X = np.array(X, dtype=np.float64)
    if args.schema in ("v53", "v54"):
        X = append_layer_relative(X, kept)
    if args.schema == "v54":
        ind = np.array([[1.0 if n.startswith("token_embd.") else 0.0,
                         1.0 if (n.startswith("output.")
                                 and not n.startswith("output_norm."))
                         else 0.0]
                        for n in kept])
        X = np.hstack([X, ind])
    tm = np.array([table[n].get("importance_mean", 0.0) for n in kept])
    logn = np.log10(np.array([table[n].get("n_elements", 1)
                              for n in kept]) + 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    feat_names = (FEATURE_NAMES_V54 if args.schema == "v54"
                  else FEATURE_NAMES if args.schema == "v52"
                  else FEATURE_NAMES_V53 if args.schema == "v53"
                  else FEATURE_NAMES_V51)
    ver = ({"v51": "gnom-v5.1", "v52": "gnom-v5.2",
            "v53": "gnom-v5.3", "v54": "gnom-v5.4"}[args.schema])
    np.savez(args.out, X=X, names=np.array(kept),
             feature_version=np.array([ver]),
             feature_names=np.array(feat_names),
             timp_mean=np.array([tm.mean()]), timp_std=np.array([tm.std()]),
             logN_med=np.array([np.median(logn)]))
    print(f"{args.out}: {X.shape[0]} tensors x {X.shape[1]}, "
          f"n_layers={n_layers}", flush=True)


if __name__ == "__main__":
    main()
