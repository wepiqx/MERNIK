#!/usr/bin/env python3
"""MoE smoothing screen: fake-quant block error for expert FFN tensors.

Compares, per expert FFN block (gate_up_exps + down_exps), the output
error of fake 4-bit quantization with/without SmoothQuant-style folds:
  in   : input-side scales from gate_inp in_sum2 (shared post-norm stream)
  down : intermediate-side scales from a proxy energy
         E_mid[j] ~= sum_i Wu[j,i]^2 * E_in[i], folded into up rows only
  both : in then down
Cheap CPU probe (no llama.cpp, no real quantization): screen alphas and
sides before spending a full quantize+KLD cycle. Real KLD decides.

Usage:
  python scripts/smooth_moe_probe.py --model M-BF16.gguf --imatrix M.imatrix.gguf
      [--layers 0,1,2,11,20,39] [--experts 0,1,2,3] [--alphas 0.05,0.1,0.2,0.5]
      [--bits 4] [--samples 8] [--out results.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gguf import GGUFReader
from gguf.quants import dequantize
from imatrix_reader import read_imatrix
from smooth_probe import channel_scales
from ssim_probe import fake_quant


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30, 30)))


def load_flat(r, name):
    t = r[name]
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float64).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--layers", default="0,1,2,11,20,39")
    ap.add_argument("--experts", default="0,1,2,3")
    ap.add_argument("--alphas", default="0.05,0.1,0.2,0.5")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x != ""]
    experts = [int(x) for x in args.experts.split(",") if x != ""]
    alphas = [float(x) for x in args.alphas.split(",") if x != ""]

    im = read_imatrix(args.imatrix)
    im_raw = {n: np.asarray(d["in_sum2_raw"], dtype=np.float64)
              for n, d in im["tensors"].items() if d.get("in_sum2_raw") is not None}
    r = GGUFReader(args.model)
    T = {t.name: t for t in r.tensors}
    rng = np.random.default_rng(7)

    # variant -> alpha -> [rel errs]
    agg = {}
    def variant_names():
        yield "base", 0.0
        for a in alphas:
            yield f"in@{a}", a
            yield f"down@{a}", a
            yield f"both@{a}", a

    for L in layers:
        e_in = im_raw.get(f"blk.{L}.ffn_gate_inp.weight")
        if e_in is None:
            print(f"blk.{L}: no gate_inp energy, skip")
            continue
        gu_name = f"blk.{L}.ffn_gate_up_exps.weight"
        gd_name = f"blk.{L}.ffn_down_exps.weight"
        if gu_name not in T or gd_name not in T:
            print(f"blk.{L}: expert tensors missing, skip")
            continue
        gu_t, gd_t = T[gu_name], T[gd_name]
        gu_dims = [int(d) for d in gu_t.shape if int(d) != 1]  # [in, out, experts]
        gd_dims = [int(d) for d in gd_t.shape if int(d) != 1]  # [in_mid, out, experts]
        n_in, n_gu_out, n_exp = gu_dims[0], gu_dims[1], gu_dims[2]
        n_mid, n_out = gd_dims[0], gd_dims[1]
        assert n_exp == gd_dims[2] and n_gu_out == 2 * n_mid, (gu_dims, gd_dims)
        GU = load_flat(T, gu_name).reshape(n_exp, n_gu_out, n_in)
        GD = load_flat(T, gd_name).reshape(n_exp, n_out, n_mid)
        e = np.maximum(e_in[:n_in], 0.0)
        e = e / max(float(e.mean()), 1e-24)
        xs = [rng.standard_normal(n_in) * np.sqrt(e) for _ in range(args.samples)]

        for ex in experts:
            if ex >= n_exp:
                continue
            Wgu = GU[ex]                      # (2*n_mid, n_in): gate rows, up rows
            Wd = GD[ex]                       # (n_out, n_mid)
            Wg, Wu = Wgu[:n_mid], Wgu[n_mid:]
            # proxy intermediate-channel energy from up rows x input energy
            e_mid = (Wu.astype(np.float64) ** 2) @ e
            for vname, alpha in variant_names():
                if vname == "base":
                    s_in = np.ones(n_in); s_out = np.ones(n_mid)
                else:
                    s_in = channel_scales(Wgu, e, alpha) if ("in" in vname or "both" in vname) else np.ones(n_in)
                    s_out = channel_scales(Wd, e_mid, alpha) if ("down" in vname or "both" in vname) else np.ones(n_mid)
                Wg_s = Wg * s_in
                Wu_s = (Wu * s_in) / s_out[:, None]
                Wd_s = Wd * s_out
                Wg_q = fake_quant(Wg_s, args.bits, args.block).reshape(Wg_s.shape)
                Wu_q = fake_quant(Wu_s, args.bits, args.block).reshape(Wu_s.shape)
                Wd_q = fake_quant(Wd_s, args.bits, args.block).reshape(Wd_s.shape)
                errs = []
                for x in xs:
                    xs_ = x / s_in
                    h0 = silu(Wg @ x) * (Wu @ x)
                    y0 = Wd @ h0
                    h1 = silu(Wg_q @ xs_) * (Wu_q @ xs_)
                    y1 = Wd_q @ h1
                    errs.append(float(np.linalg.norm(y1 - y0) / max(np.linalg.norm(y0), 1e-12)))
                agg.setdefault(vname, []).extend(errs)
        print(f"blk.{L} done", flush=True)

    results = {k: {"mean_rel_err": float(np.mean(v)), "n": len(v)}
               for k, v in sorted(agg.items())}
    base = results.get("base", {}).get("mean_rel_err", 0.0)
    for k, v in results.items():
        delta = (v["mean_rel_err"] / base - 1.0) * 100.0 if base > 0 else 0.0
        print(f"{k:12s} rel_err={v['mean_rel_err']:.4f}  ({delta:+.1f}% vs base, n={v['n']})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"bits": args.bits, "results": results}, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
