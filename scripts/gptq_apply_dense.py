#!/usr/bin/env python3
"""Dense-allocation GPTQ: surgically replace Q4_K/Q6_K payloads in a stock
Q4_K_M baseline GGUF with native GPTQ payloads (BF16 source weights +
Gram dumps). Dense tensors use their gram directly; expert tensors use
per-expert grams with optional shrinkage to the pooled expert Hessian.
Tensors without grams (token_embd) keep baseline payload. Everything else
byte-identical to baseline. Streams one tensor at a time."""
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
from gguf.quants import dequantize, GGMLQuantizationType as GQ
from gptq_core import weighted_rel_err
from gptq_q4k_spike import gptq_q4k, pack_q4k, params_to_arrays, load_expert_manifests, slice_weights
from gptq_q6k import gptq_q6k, pack_q6k, params_to_arrays_q6k
from gptq_ggml import load_lib, Codec, block_gptq

# Types handled via ggml-native block GPTQ (IQ lattice + Q8_0/Q5_K):
GGML_BLOCK_TYPES = {8, 13, 16, 17, 18, 19, 21, 22, 23, 29}


def load_manifests(gram_dir):
    """Returns (dense {name:(d,tok,path)}, experts {name:{ex:(d,tok,path)}})."""
    dense, experts = {}, {}
    for root, _dirs, files in os.walk(gram_dir):
        if "manifest.txt" not in files:
            continue
        for line in open(os.path.join(root, "manifest.txt")):
            p = line.split()
            if len(p) != 3:
                continue
            key, d_in, tok = p[0], int(p[1]), int(p[2])
            path = os.path.join(root, key + ".gram.f32")
            import re
            m = re.match(r"^(.*)\.exp(\d+)$", key)
            if m:
                experts.setdefault(m.group(1), {})[int(m.group(2))] = (d_in, tok, path)
            else:
                dense[key] = (d_in, tok, path)
    return dense, experts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--gram-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--damp", type=float, default=0.1)
    ap.add_argument("--shrink-alpha", type=float, default=256.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-tensors", type=int, default=0)
    ap.add_argument("--types", default="Q4_K",
                    help="comma-separated target tier names (default Q4_K only; "
                         "Q6_K/Q5_K/Q8_0/IQ2_XXS/IQ3_S/IQ2_S/IQ1_M optional)")
    ap.add_argument("--no-base-log", action="store_true",
                    help="skip baseline payload dequantization/Hessian logging (faster)")
    args = ap.parse_args()

    if os.path.abspath(args.out) == os.path.abspath(args.baseline):
        raise SystemExit("refusing to modify baseline in place")

    dev = args.device if torch.cuda.is_available() else "cpu"
    dense_g, expert_g = load_manifests(args.gram_dir)
    rb = GGUFReader(args.baseline)
    _want = {int(GQ[s]) for s in args.types.split(",") if s.strip()}
    targets = []
    for t in rb.tensors:
        tt = int(t.tensor_type)
        if tt not in _want:
            continue
        if t.name in dense_g or t.name in expert_g:
            targets.append(t)
    _lib = load_lib() if any(int(t.tensor_type) in GGML_BLOCK_TYPES for t in targets) else None
    _codecs = {}

    def get_codec(tt):
        if tt not in _codecs:
            _codecs[tt] = Codec(_lib, tt)
        return _codecs[tt]

    print(f"GPTQ target tensors: {len(targets)}", flush=True)
    if args.limit_tensors:
        targets = targets[:args.limit_tensors]

    shutil.copyfile(args.baseline, args.out)
    rs = GGUFReader(args.source)
    Ts = {t.name: t for t in rs.tensors}
    fout = open(args.out, "r+b")
    t_start = time.time()

    for ti, tb in enumerate(targets):
        name = tb.name
        tt = int(tb.tensor_type)
        is_q6 = tt == int(GQ.Q6_K)
        ts = Ts[name]
        _shape = [int(d) for d in ts.shape]
        if len(_shape) == 3:
            cols, rows, n_expert = _shape
            slice_idx = list(range(n_expert))
            is_exp = True
        else:
            cols, rows = _shape
            n_expert = 1
            slice_idx = [None]
            is_exp = False
        use_ggml = tt in GGML_BLOCK_TYPES
        block_bytes = get_codec(tt).bpb if use_ggml else (210 if is_q6 else 144)
        slice_bytes = rows * (cols // 256) * block_bytes
        assert slice_bytes * n_expert == int(tb.n_bytes), name

        # shrinkage pool for expert tensors
        pool_mean = None
        HA = {}
        if is_exp and args.shrink_alpha > 0 and name in expert_g:
            pool_sum, pool_tok = None, 0
            for ex0, (_d0, tok0, path0) in expert_g[name].items():
                H0 = np.fromfile(path0, dtype=np.float32).reshape(cols, cols)
                HA[ex0] = H0
                pool_sum = H0.copy() if pool_sum is None else pool_sum + H0
                pool_tok += tok0
            if pool_sum is not None and pool_tok > 0:
                pool_mean = pool_sum / pool_tok
            del pool_sum

        errs_new, errs_base, skipped = [], [], 0
        for ex in slice_idx:
            Wsl = slice_weights(ts, ex, rows, cols)
            if ex is None:
                if name not in dense_g:
                    skipped += 1
                    continue
                d_in, _tok, path = dense_g[name]
                H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            else:
                if ex not in expert_g.get(name, {}):
                    skipped += 1
                    continue
                d_in, _tok, path = expert_g[name][ex]
                assert d_in == cols
                if pool_mean is not None:
                    H = (HA[ex] + args.shrink_alpha * pool_mean).astype(np.float32)
                else:
                    H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            Wt = torch.tensor(Wsl, device=dev)
            Ht = torch.tensor(H, device=dev)
            if use_ggml:
                packed_arr, Qn = block_gptq(Wt, Ht, get_codec(tt), args.damp)
                packed = packed_arr.tobytes()
            elif is_q6:
                Qn, codes, params = gptq_q6k(Wt, Ht, args.damp)
                sc, d = params_to_arrays_q6k(params)
                packed = pack_q6k(codes.cpu().numpy(), sc, d)
            else:
                Qn, codes, params = gptq_q4k(Wt, Ht, args.damp)
                ls, lm, d, dmin = params_to_arrays(params, rows)
                packed = pack_q4k(codes.cpu().numpy(), ls, lm, d, dmin)
            assert len(packed) == slice_bytes, (name, len(packed), slice_bytes)
            off = int(tb.data_offset) + (ex or 0) * slice_bytes
            fout.seek(off)
            fout.write(packed)
            errs_new.append(weighted_rel_err(Wt, Qn, Ht))
            if not args.no_base_log:
                Qb = torch.tensor(slice_weights(tb, ex, rows, cols), device=dev)
                errs_base.append(weighted_rel_err(Wt, Qb, Ht))
                del Qb
            del Wt, Ht, Qn
            torch.cuda.empty_cache()
        fout.flush()
        tn = GQ(tt).name
        _hb = f"{np.mean(errs_base):.6f}" if errs_base else "skip"
        print(f"[{ti+1}/{len(targets)}] {name} ({tn}): slices={len(errs_new)} skipped={skipped} "
              f"hess_new={np.mean(errs_new):.6f} hess_base={_hb} "
              f"elapsed={time.time()-t_start:.0f}s", flush=True)
        del HA
        if pool_mean is not None:
            del pool_mean
        gc.collect()
    fout.close()
    print(f"done elapsed={time.time()-t_start:.0f}s out={args.out} size={os.path.getsize(args.out)} "
          f"baseline_size={os.path.getsize(args.baseline)}", flush=True)
    assert os.path.getsize(args.out) == os.path.getsize(args.baseline)


if __name__ == "__main__":
    main()
