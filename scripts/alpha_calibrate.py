#!/usr/bin/env python3
"""Estimate per-model alpha from paired Q4/Q3 damage labels.

    python scripts/alpha_calibrate.py \
      --q4 assets/labels/pool/rl4b_q4.jsonl \
      --q3 assets/labels/pool/rl4b_q3.jsonl \
      --out models/alpha_rl4b.json

alpha = log2(sum(D_Q3) / sum(D_Q4)) / (bpw(Q4_K) - bpw(Q3_K))

The aggregate ratio is deliberate: a median of per-unit ratios is unstable
when D_Q4 is near zero. Only units with finite positive damage at both tiers
enter the estimate; censored and zero-damage units are counted, never imputed.
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import TIER_BPW


def read_labels(path, field):
    out = {}
    skipped = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("unit") == "BASELINE":
                continue
            v = d.get(field)
            try:
                v = float(v)
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not math.isfinite(v):
                skipped += 1
                continue
            out[d["unit"]] = {"value": v, "tensors": d.get("tensors", [])}
    return out, skipped


def load_pairs(q4_path, q3_path, field):
    q4, s4 = read_labels(q4_path, field)
    q3, s3 = read_labels(q3_path, field)
    units = []
    skipped = s4 + s3
    for unit in sorted(set(q4) & set(q3)):
        d4 = q4[unit]["value"]
        d3 = q3[unit]["value"]
        if d4 <= 0.0 or d3 <= 0.0:
            skipped += 1
            continue
        units.append({
            "unit": unit,
            "tensors": q4[unit]["tensors"] or q3[unit]["tensors"],
            "d4": d4,
            "d3": d3,
            "alpha": math.log2(d3 / d4) / (TIER_BPW["Q4_K"] - TIER_BPW["Q3_K"]),
            "weight": d4,
        })
    return units, skipped


def aggregate_alpha(units, delta_bpw):
    s4 = sum(u["d4"] for u in units)
    s3 = sum(u["d3"] for u in units)
    if s4 <= 0.0 or s3 <= 0.0:
        return None
    return math.log2(s3 / s4) / delta_bpw


def bootstrap(units, delta_bpw, n_boot, seed):
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [units[rng.randrange(len(units))] for _ in units]
        a = aggregate_alpha(sample, delta_bpw)
        if a is not None and math.isfinite(a):
            vals.append(a)
    vals.sort()

    def pct(p):
        if not vals:
            return None
        k = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return vals[k]

    return {
        "n": len(vals),
        "p2_5": pct(0.025),
        "p10": pct(0.10),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p97_5": pct(0.975),
    }


def summarize(units, delta_bpw, prior, prior_units, n_boot, seed):
    alpha_hat = aggregate_alpha(units, delta_bpw)
    n = len(units)
    alpha_shrunk = None
    if alpha_hat is not None:
        alpha_shrunk = (n * alpha_hat + prior_units * prior) / (n + prior_units)
    return {
        "delta_bpw": delta_bpw,
        "n_units": n,
        "sum_d4": sum(u["d4"] for u in units),
        "sum_d3": sum(u["d3"] for u in units),
        "ratio_d3_d4": (sum(u["d3"] for u in units) /
                        sum(u["d4"] for u in units)) if units else None,
        "alpha_hat": alpha_hat,
        "alpha_prior": prior,
        "prior_units": prior_units,
        "alpha_shrunk": alpha_shrunk,
        "bootstrap": bootstrap(units, delta_bpw, n_boot, seed),
        "units": units,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", required=True)
    ap.add_argument("--q3", required=True)
    ap.add_argument("--field", default="damage_kld")
    ap.add_argument("--name", default=None)
    ap.add_argument("--prior", type=float, default=2.3)
    ap.add_argument("--prior-units", type=float, default=8.0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    units, skipped = load_pairs(args.q4, args.q3, args.field)
    delta_bpw = TIER_BPW["Q4_K"] - TIER_BPW["Q3_K"]
    result = summarize(units, delta_bpw, args.prior, args.prior_units,
                       args.bootstrap, args.seed)
    result["name"] = args.name or os.path.basename(args.q4).replace("_q4.jsonl", "")
    result["q4"] = args.q4
    result["q3"] = args.q3
    result["field"] = args.field
    result["n_skipped"] = skipped

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2, sort_keys=True)

    b = result["bootstrap"]
    print(f"{result['name']}: n={result['n_units']} skipped={skipped} "
          f"alpha_hat={result['alpha_hat']:.3f} "
          f"shrunk={result['alpha_shrunk']:.3f} "
          f"bootstrap p10/p50/p90="
          f"{b['p10']:.3f}/{b['p50']:.3f}/{b['p90']:.3f}")
    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
