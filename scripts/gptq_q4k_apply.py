#!/usr/bin/env python3
"""Surgically replace Q4_K payloads in a baseline GGUF with native
Q4_K-GPTQ payloads (source BF16 weights + Gram dumps). Everything else
in the output file stays byte-identical to the baseline: same header,
offsets, sizes and tensor types; only the selected Q4_K expert tensor
payloads are rewritten in place. Experts without a Gram keep the
baseline payload. Streams one tensor/expert slice at a time.
"""
import argparse
import gc
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf import GGUFReader
from gguf.quants import dequantize, GGMLQuantizationType as GQ, Q4_K
from gptq_core import weighted_rel_err
from gptq_q4k_spike import load_expert_manifests, slice_weights, compensate_slice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--source", required=True, help="BF16 source GGUF")
    ap.add_argument("--gram-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--shrink-alpha", type=float, default=0.0,
                    help="empirical-Bayes shrinkage: H_eff = H_sum[e] + alpha * pooled_mean_H")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-tensors", type=int, default=0)
    ap.add_argument("--no-base-log", action="store_true",
                    help="skip baseline payload dequantization/Hessian logging (faster)")
    args = ap.parse_args()

    if os.path.abspath(args.out) == os.path.abspath(args.baseline):
        raise SystemExit("refusing to modify baseline in place")

    dev = args.device if torch.cuda.is_available() else "cpu"
    groups = load_expert_manifests(args.gram_dir)
    rb = GGUFReader(args.baseline)
    Tb = {t.name: t for t in rb.tensors}
    targets = [t for t in rb.tensors if int(t.tensor_type) == int(GQ.Q4_K)]
    print(f"Q4_K target tensors: {len(targets)}")
    if args.limit_tensors:
        targets = targets[:args.limit_tensors]

    shutil.copyfile(args.baseline, args.out)
    rs = GGUFReader(args.source)
    Ts = {t.name: t for t in rs.tensors}

    fout = open(args.out, "r+b")
    t_start = time.time()
    n_done = 0
    for ti, tb in enumerate(targets):
        name = tb.name
        ts = Ts[name]
        _shape = [int(d) for d in ts.shape]
        if len(_shape) != 3:
            # Dense (non-expert) Q4_K tensor, e.g. token_embd at small
            # budgets: keep the baseline payload (no expert Grams for it).
            print(f"[{ti+1}/{len(targets)}] {name}: skip non-expert "
                  f"shape={_shape}", flush=True)
            continue
        cols, rows, n_expert = _shape[0], _shape[1], _shape[2]
        slice_bytes = (rows * (cols // 256)) * 144
        assert slice_bytes * n_expert == int(tb.n_bytes), name
        avail = groups.get(name, {})
        errs_new, errs_base, skipped = [], [], 0
        pool_mean = None
        HA = {}
        if args.shrink_alpha > 0:
            pool_sum, pool_tok = None, 0
            for ex0, (_d0, tok0, path0) in avail.items():
                H0 = np.fromfile(path0, dtype=np.float32).reshape(cols, cols)
                HA[ex0] = H0
                pool_sum = H0.copy() if pool_sum is None else pool_sum + H0
                pool_tok += tok0
            if pool_sum is not None and pool_tok > 0:
                pool_mean = pool_sum / pool_tok
            del pool_sum
        for ex in range(n_expert):
            if ex not in avail:
                skipped += 1
                continue
            d_in, tokens, path = avail[ex]
            assert d_in == cols, (name, ex, d_in, cols)
            if args.shrink_alpha > 0 and pool_mean is not None:
                H = (HA[ex] + args.shrink_alpha * pool_mean).astype(np.float32)
            else:
                H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            Wt = torch.tensor(slice_weights(ts, ex, rows, cols), device=dev)
            Ht = torch.tensor(H, device=dev)
            packed, Qn = compensate_slice(Wt, Ht, int(tb.tensor_type), args.damp)
            assert len(packed) == slice_bytes
            # gguf-py TensorInfo.data_offset is an absolute file offset
            fout.seek(int(tb.data_offset) + ex * slice_bytes)
            fout.write(packed)
            errs_new.append(weighted_rel_err(Wt, Qn, Ht))
            if not args.no_base_log:
                Qb = torch.tensor(slice_weights(tb, ex, rows, cols), device=dev)
                errs_base.append(weighted_rel_err(Wt, Qb, Ht))
                del Qb
            del Wt, Ht, Qn
            torch.cuda.empty_cache()
        fout.flush()
        n_done += 1
        _hb = f"{np.mean(errs_base):.6f}" if errs_base else "skip"
        print(f"[{ti+1}/{len(targets)}] {name}: experts={len(errs_new)} skipped={skipped} "
              f"hess_new={np.mean(errs_new):.6f} hess_base={_hb} "
              f"elapsed={time.time()-t_start:.0f}s", flush=True)
        gc.collect()
    fout.close()
    print(f"done tensors={n_done} elapsed={time.time()-t_start:.0f}s out={args.out} "
          f"size={os.path.getsize(args.out)} baseline_size={os.path.getsize(args.baseline)}")
    assert os.path.getsize(args.out) == os.path.getsize(args.baseline)


if __name__ == "__main__":
    main()
