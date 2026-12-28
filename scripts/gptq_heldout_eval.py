#!/usr/bin/env python3
"""Held-out GPTQ evaluation on RL reasoning Grams (Phase 0).

Trains GPTQ variants on Gram set A (blk.0-1 capture) and evaluates
Hessian relative error on disjoint Gram set B. Candidates: baseline
payload, custom RTN, GPTQ damp {0.01,0.1}, shrinkage to pooled Hessian
alpha {32,256,1024}, damp0.1+shrink256, identity-fallback<256 tokens.
"""
from pathlib import Path
import argparse
import gc
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf import GGUFReader
from gguf.quants import dequantize
from gptq_core import weighted_rel_err
from gptq_q4k_spike import gptq_q4k, rtn_q4k


def load_manifest(gram_dir):
    man = {}
    with open(os.path.join(gram_dir, "manifest.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                man[p[0]] = (int(p[1]), int(p[2]), os.path.join(gram_dir, p[0] + ".gram.f32"))
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--baseline")
    ap.add_argument("--gram-a", required=True)
    ap.add_argument("--gram-b", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_root = os.environ.get("MERNIK_DATA_ROOT")
    if (not args.source or not args.baseline) and not data_root:
        ap.error("set MERNIK_DATA_ROOT or pass both --source and --baseline")
    if data_root:
        data_root = Path(data_root)
    args.source = args.source or str(data_root / "Downloads/Zaya1.5-8B-Diffusion-bf16.gguf")
    args.baseline = args.baseline or str(data_root / "assets/models/Zaya1.5-8B-Diffusion-MERNIK-Gnom-v531-5200.gguf")

    dev = args.device if torch.cuda.is_available() else "cpu"
    manA = load_manifest(args.gram_a)
    manB = load_manifest(args.gram_b)

    rs = GGUFReader(args.source)
    Ts = {t.name: t for t in rs.tensors}
    rb = GGUFReader(args.baseline)
    Tb = {t.name: t for t in rb.tensors}

    tensors = ["blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight",
               "blk.1.ffn_gate_up_exps.weight", "blk.1.ffn_down_exps.weight"]
    candidates = ["baseline", "rtn", "gptq_d01", "gptq_d10",
                  "gptq_d01_s32", "gptq_d01_s256", "gptq_d01_s1024",
                  "gptq_d10_s256", "gptq_d01_fb256"]
    results = {c: [] for c in candidates}
    lines = []

    def hdr(man, name, ex):
        key = f"{name}.exp{ex}"
        return man.get(key)

    for name in tensors:
        Wfull = np.asarray(dequantize(Ts[name].data, Ts[name].tensor_type), dtype=np.float32)
        Qfull = np.asarray(dequantize(Tb[name].data, Tb[name].tensor_type), dtype=np.float32)
        n_expert = Wfull.shape[0]
        # pooled A Hessian mean for this tensor
        pool_sum = None
        pool_tok = 0
        HA = {}
        for ex in range(n_expert):
            e = hdr(manA, name, ex)
            if e:
                d_in, tok, path = e
                H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
                HA[ex] = (H, tok)
                pool_sum = H.copy() if pool_sum is None else pool_sum + H
                pool_tok += tok
        pool_mean = pool_sum / max(pool_tok, 1)
        for ex in range(n_expert):
            eb = hdr(manB, name, ex)
            if ex not in HA or eb is None:
                lines.append(f"{name} exp{ex}: SKIP (A={'y' if ex in HA else 'n'} B={'y' if eb else 'n'})")
                continue
            d_in, tokA = HA[ex][0].shape[0], HA[ex][1]
            _, tokB, pathB = eb
            HB = np.fromfile(pathB, dtype=np.float32).reshape(d_in, d_in)
            W = torch.tensor(Wfull[ex], device=dev)
            HBt = torch.tensor(HB, device=dev)
            Qb = torch.tensor(Qfull[ex], device=dev)
            errs = {}
            errs["baseline"] = weighted_rel_err(W, Qb, HBt)
            Qr, _, _ = rtn_q4k(W)
            errs["rtn"] = weighted_rel_err(W, Qr, HBt)
            del Qr

            def run_gptq(Hnp, damp):
                Ht = torch.tensor(Hnp, device=dev)
                Q, _, _ = gptq_q4k(W, Ht, damp_percent=damp)
                e = weighted_rel_err(W, Q, HBt)
                del Ht, Q
                torch.cuda.empty_cache()
                return e

            errs["gptq_d01"] = run_gptq(HA[ex][0], 0.01)
            errs["gptq_d10"] = run_gptq(HA[ex][0], 0.1)
            for cname, alpha in [("gptq_d01_s32", 32), ("gptq_d01_s256", 256), ("gptq_d01_s1024", 1024)]:
                Heff = HA[ex][0] + alpha * pool_mean
                errs[cname] = run_gptq(Heff.astype(np.float32), 0.01)
                del Heff
            Heff = HA[ex][0] + 256 * pool_mean
            errs["gptq_d10_s256"] = run_gptq(Heff.astype(np.float32), 0.1)
            del Heff
            errs["gptq_d01_fb256"] = errs["baseline"] if tokA < 256 else errs["gptq_d01"]
            for c in candidates:
                results[c].append(errs[c])
            row = " ".join(f"{c}={errs[c]:.6f}" for c in candidates)
            lines.append(f"{name} exp{ex} tokA={tokA} tokB={tokB}: {row}")
            print(lines[-1], flush=True)
            del W, HBt, Qb
            torch.cuda.empty_cache()
        del Wfull, Qfull
        gc.collect()

    print("\n=== SUMMARY (held-out B Hessian rel err) ===")
    base = results["baseline"]
    for c in candidates:
        v = results[c]
        wins = sum(1 for a, b in zip(v, base) if a < b)
        print(f"{c:16s} mean={statistics.mean(v):.6f} median={statistics.median(v):.6f} "
              f"vs_base_mean={statistics.mean(v)/statistics.mean(base):.3f}x wins={wins}/{len(v)}")
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
