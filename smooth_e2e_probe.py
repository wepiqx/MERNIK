#!/usr/bin/env python3
"""End-to-end SmoothQuant probe: quantize the folded block, not W' alone.

The old smooth_probe measured ||W' - Q(W')||. That ignores the inverse
activation scale x/s and flatters smoothing. This probe compares the actual
block output y = W x with y' = Q(W')(x/s), using per-channel activation
energy from in_sum2.

The ffn_down fold scales only ffn_up output rows: silu(g) * (u/s) = h/s.
Scaling both gate and up rows is the old v1 bug; it changes silu's input.

A better probe is still not a verdict: Spark 1.7B showed a mini-corpus PPL
win but worse wiki KLD vs F16. Real KLD decides.

Usage:
  python smooth_e2e_probe.py --model Spark-1.7B-F16.gguf \
      --imatrix Spark-1.7B-imatrix.gguf --alpha 0.1 0.2 0.3
"""
import argparse
import json
import os
import sys

import numpy as np
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imatrix_reader import read_imatrix
from smooth_probe import channel_scales
from ssim_probe import fake_quant


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30, 30)))


def rel_err(y, yq):
    return float(np.linalg.norm(y - yq) /
                 max(np.linalg.norm(y), 1e-12))


def load_w(T, name):
    t = T.get(name)
    if t is None:
        return None
    return np.asarray(t.data, dtype=np.float32)


def q4(w, bits, block):
    return fake_quant(w, bits, block).reshape(w.shape)


def sample_x(rng, energy, n):
    e = np.asarray(energy, dtype=np.float64)[:n]
    e = np.maximum(e, 0.0)
    m = float(e.mean())
    if m > 0:
        e = e / m
    return rng.normal(size=n) * np.sqrt(e)


def load_ffn(T, e, L):
    names = {k: f"blk.{L}.{k}.weight" for k in
             ("ffn_gate", "ffn_up", "ffn_down")}
    Wg = load_w(T, names["ffn_gate"])
    Wu = load_w(T, names["ffn_up"])
    Wd = load_w(T, names["ffn_down"])
    if Wg is None or Wu is None or Wd is None:
        return None
    eg = e.get(names["ffn_gate"])
    eu = e.get(names["ffn_up"])
    ed = e.get(names["ffn_down"])
    if eg is None or eu is None or ed is None:
        return None
    if Wg.shape[-1] != eg.shape[0] or Wu.shape[-1] != eu.shape[0]:
        return None
    if Wd.shape[-1] != ed.shape[0]:
        return None
    if Wg.shape[0] != Wd.shape[-1]:
        return None
    return {"L": L, "Wg": Wg, "Wu": Wu, "Wd": Wd,
            "eg": eg, "eu": eu, "ed": ed}


def eval_ffn(data, alpha, samples, rng, bits, block,
             skip_down=False, skip_in=False):
    Wg, Wu, Wd = data["Wg"], data["Wu"], data["Wd"]
    eg, eu, ed = data["eg"], data["eu"], data["ed"]
    e_in = 0.5 * (np.asarray(eg, dtype=np.float64) +
                  np.asarray(eu, dtype=np.float64))
    if skip_in:
        s_in = np.ones(Wg.shape[-1], dtype=np.float64)
    else:
        s_g = channel_scales(Wg, eg, alpha)
        s_u = channel_scales(Wu, eu, alpha)
        s_in = np.sqrt(np.maximum(s_g, 1e-24) * np.maximum(s_u, 1e-24))
    if skip_down:
        s_out = np.ones(Wd.shape[-1], dtype=np.float64)
    else:
        s_out = channel_scales(Wd, ed, alpha)

    Wg_s = Wg.astype(np.float64) * s_in
    Wu_s = Wu.astype(np.float64) * s_in
    Wd_s = Wd.astype(np.float64) * s_out
    if not skip_down:
        Wu_s = Wu_s / s_out[:, None]

    Wgq = q4(Wg, bits, block)
    Wuq = q4(Wu, bits, block)
    Wdq = q4(Wd, bits, block)
    Wgq_s = q4(Wg_s, bits, block)
    Wuq_s = q4(Wu_s, bits, block)
    Wdq_s = q4(Wd_s, bits, block)

    ein0 = ein1 = efull0 = efull1 = drift = 0.0
    for _ in range(samples):
        x0 = sample_x(rng, e_in, Wg.shape[-1])
        x0s = x0 / s_in
        h0 = silu(Wg @ x0) * (Wu @ x0)
        h0q = silu(Wgq @ x0) * (Wuq @ x0)
        h1 = silu(Wg_s @ x0s) * (Wu_s @ x0s)
        h1q = silu(Wgq_s @ x0s) * (Wuq_s @ x0s)
        y0 = Wd @ h0
        y0q = Wdq @ h0q
        y1 = Wd_s @ h1
        y1q = Wdq_s @ h1q
        ein0 += rel_err(h0, h0q)
        ein1 += rel_err(h0, h1q)
        efull0 += rel_err(y0, y0q)
        efull1 += rel_err(y0, y1q)
        drift += rel_err(y0, y1)
    return {
        "layer": data["L"],
        "ffn_in_base": ein0 / samples,
        "ffn_in_smooth": ein1 / samples,
        "ffn_base": efull0 / samples,
        "ffn_smooth": efull1 / samples,
        "drift": drift / samples,
    }


def load_attn(T, e, L):
    base = f"blk.{L}."
    out = []
    for k in ("attn_qkv", "attn_q", "attn_k", "attn_v"):
        name = base + k + ".weight"
        W = load_w(T, name)
        if W is None:
            continue
        en = e.get(name)
        if en is None or W.shape[-1] != en.shape[0]:
            continue
        out.append({"name": k, "W": W, "e": en})
    return out


def eval_attn(items, alpha, samples, rng, bits, block):
    out = []
    for item in items:
        W, en = item["W"], item["e"]
        s = channel_scales(W, en, alpha)
        W_s = W.astype(np.float64) * s
        Wq = q4(W, bits, block)
        Wq_s = q4(W_s, bits, block)
        b0 = b1 = 0.0
        for _ in range(samples):
            x0 = sample_x(rng, en, W.shape[-1])
            x0s = x0 / s
            y0 = W @ x0
            y0q = Wq @ x0
            y1q = Wq_s @ x0s
            b0 += rel_err(y0, y0q)
            b1 += rel_err(y0, y1q)
        out.append({"name": item["name"],
                    "base": b0 / samples,
                    "smooth": b1 / samples})
    return out


def parse_layers(spec, n_layers):
    if not spec:
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [x for x in out if 0 <= x < n_layers]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--alpha", type=float, nargs="+",
                    default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--layers", default=None)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--skip-down", action="store_true",
                    help="do not smooth ffn_down (isolate gate/up input fold)")
    ap.add_argument("--skip-in", action="store_true",
                    help="do not smooth gate/up input (isolate down fold)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    r = gguf.GGUFReader(args.model)
    T = {t.name: t for t in r.tensors}
    n_layers = 0
    for name in T:
        if name.startswith("blk."):
            try:
                n_layers = max(n_layers, int(name.split(".")[1]) + 1)
            except ValueError:
                pass
    layers = parse_layers(args.layers, n_layers)

    im = read_imatrix(args.imatrix)
    e = {n: np.asarray(d["in_sum2_raw"], dtype=np.float64)
         for n, d in im["tensors"].items()
         if d.get("in_sum2_raw") is not None}
    print(f"model: {args.model}")
    print(f"layers: {layers[0]}..{layers[-1]} ({len(layers)})  "
          f"samples: {args.samples}  bits: {args.bits}  block: {args.block}",
          flush=True)

    report = {"model": args.model, "imatrix": args.imatrix,
              "samples": args.samples, "bits": args.bits,
              "block": args.block, "alpha": {}}
    per_alpha = {a: {"ffn_rows": [], "attn_rows": []}
                 for a in args.alpha}

    for L in layers:
        fd = load_ffn(T, e, L)
        ad = [] if args.no_attn else load_attn(T, e, L)
        for alpha in args.alpha:
            if fd is not None:
                row = eval_ffn(fd, alpha, args.samples,
                               np.random.default_rng(args.seed + L),
                               args.bits, args.block,
                               skip_down=args.skip_down,
                               skip_in=args.skip_in)
                per_alpha[alpha]["ffn_rows"].append(row)
            if ad:
                ar = eval_attn(ad, alpha, args.samples,
                               np.random.default_rng(args.seed + L),
                               args.bits, args.block)
                per_alpha[alpha]["attn_rows"].extend(ar)
        if (L + 1) % 4 == 0 or L == layers[-1]:
            print(f"  layer {L + 1}/{layers[-1] + 1}", flush=True)

    def agg(rows, key0, key1):
        if not rows:
            return None
        a = float(np.mean([r[key0] for r in rows]))
        b = float(np.mean([r[key1] for r in rows]))
        return {"base": a, "smooth": b,
                "delta_pct": 100.0 * (b - a) / max(a, 1e-12)}

    for alpha in args.alpha:
        print(f"\n=== alpha={alpha} ===")
        rows = per_alpha[alpha]["ffn_rows"]
        arows = per_alpha[alpha]["attn_rows"]
        ffn_full = agg(rows, "ffn_base", "ffn_smooth")
        ffn_in = agg(rows, "ffn_in_base", "ffn_in_smooth")
        attn = agg(arows, "base", "smooth") if arows else None
        drift = max(r["drift"] for r in rows) if rows else None
        for label, d in (("FFN full", ffn_full), ("FFN gate/up", ffn_in),
                         ("attn qkv", attn)):
            if d is None:
                continue
            print(f"  {label:12s} base={d['base']:.6f}  "
                  f"smooth={d['smooth']:.6f}  "
                  f"delta={d['delta_pct']:+.1f}%")
        if drift is not None:
            print(f"  fold drift max={drift:.2e}")
        report["alpha"][str(alpha)] = {
            "ffn_full": ffn_full,
            "ffn_gate_up": ffn_in,
            "attn_qkv": attn,
            "drift_max": drift,
            "per_layer": rows,
            "per_attn": arows,
        }

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                    exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
