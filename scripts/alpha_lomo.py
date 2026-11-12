#!/usr/bin/env python3
"""Leave-one-model-out test for per-unit alpha prediction.

    python scripts/alpha_lomo.py
    python scripts/alpha_lomo.py --model both --out /tmp/alpha_lomo.json

Target: alpha_i = log2(D_Q3_i / D_Q4_i) / delta_bpw.
Features: the same 18 per-tensor columns Gnom uses, aggregated per unit with
the same per-model centering as gnom/train_gnom.py.

The constant baseline is the bar. If a learned model cannot beat it on a
held-out model, an alpha head would memorize the training model, not learn
the decay law.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alpha_calibrate import load_pairs
from constants import TIER_BPW
from tinynet import forward, init_params, train

DEFAULT_PAIRS = [
    ("rl17",
     "assets/labels/pool/rl17_q4.jsonl",
     "assets/labels/pool/rl17_q3.jsonl",
     "gnom/features/spark17.npz"),
    ("rl4b",
     "assets/labels/pool/rl4b_q4.jsonl",
     "assets/labels/pool/rl4b_q3.jsonl",
     "gnom/features/spark4b.npz"),
]


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and sorted_a[j] == sorted_a[i]:
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0
            ranks[order[i:j]] = avg
        i = j
    return ranks


def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def weighted_mae(pred, y, w):
    w = np.asarray(w, dtype=float)
    return float(np.sum(w * np.abs(np.asarray(pred) - np.asarray(y))) / np.sum(w))


def unit_features(units, features_path):
    z = np.load(features_path, allow_pickle=True)
    X0 = np.asarray(z["X"], dtype=np.float64)
    names = [str(t) for t in z["names"]]
    tmu = float(z["timp_mean"][0]) if "timp_mean" in z else 0.0
    tsd = float(z["timp_std"][0]) if "timp_std" in z else 1.0
    lmed = float(z["logN_med"][0]) if "logN_med" in z else 0.0
    row = {n: i for i, n in enumerate(names)}
    wmed = np.median(X0[:, 12:16], axis=0) if X0.shape[1] >= 16 else None

    X, y, w, tags, missing = [], [], [], [], []
    for u in units:
        idx = [row[t] for t in u["tensors"] if t in row]
        if not idx:
            missing.append(u["unit"])
            continue
        A = X0[idx].copy()
        if wmed is not None:
            A[:, 12:16] -= wmed
        g = A.mean(axis=0)
        g[8] = (A[:, 8].mean() - tmu) / (tsd + 1e-12)
        g[9] = (A[:, 9].max() - tmu) / (tsd + 1e-12)
        g[7] = A[:, 7].mean() - lmed
        X.append(g)
        y.append(u["alpha"])
        w.append(u["weight"])
        tags.append(u["unit"])
    return np.asarray(X), np.asarray(y), np.asarray(w), tags, missing


def fit_ridge(X, y, w, l2):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    A = (X - mu) / sd
    ym = float(np.average(y, weights=w))
    Aw = A * np.sqrt(w[:, None])
    yw = (y - ym) * np.sqrt(w)
    coef = np.linalg.solve(Aw.T @ Aw + l2 * np.eye(A.shape[1]), Aw.T @ yw)
    return {"mu": mu, "sd": sd, "ym": ym, "coef": coef}


def predict_ridge(model, X):
    A = (X - model["mu"]) / model["sd"]
    return A @ model["coef"] + model["ym"]


def cv_l2(X, y, w, l2s, folds, seed):
    rng = np.random.default_rng(seed)
    n = len(X)
    folds = max(2, min(folds, n))
    idx = rng.permutation(n)
    parts = np.array_split(idx, folds)
    scores = {}
    for l2 in l2s:
        errs = []
        for part in parts:
            va = np.zeros(n, dtype=bool)
            va[part] = True
            tr = ~va
            if tr.sum() < 4:
                continue
            m = fit_ridge(X[tr], y[tr], w[tr], l2)
            errs.append(weighted_mae(predict_ridge(m, X[va]), y[va], w[va]))
        scores[l2] = float(np.mean(errs)) if errs else float("inf")
    best = min(scores, key=scores.get)
    return best, scores


def fit_mlp(X, y, w, seed, epochs):
    xm = X.mean(axis=0)
    xs = X.std(axis=0) + 1e-12
    Xs = (X - xm) / xs
    ym = float(np.average(y, weights=w))
    ys = float(np.sqrt(np.average((y - ym) ** 2, weights=w))) + 1e-12
    ps = init_params([X.shape[1], 32, 16, 1], seed=seed)
    train(ps, Xs, (y - ym) / ys, lr=3e-3, epochs=epochs, l2=1e-4,
          sample_w=w, dropout=0.0, noise_std=0.02, val_frac=0.2,
          seed=seed, log_every=10 ** 9)
    return {"xm": xm, "xs": xs, "ym": ym, "ys": ys, "ps": ps}


def predict_mlp(model, X):
    Xs = (X - model["xm"]) / model["xs"]
    return forward(model["ps"], Xs)[0][-1].ravel() * model["ys"] + model["ym"]


def evaluate(name, pred, y, w):
    return {
        "name": name,
        "wmae": weighted_mae(pred, y, w),
        "mae": float(np.mean(np.abs(np.asarray(pred) - y))),
        "spearman": spearman(pred, y),
        "pearson": pearson(pred, y),
        "n": int(len(y)),
    }


def parse_pairs(args):
    if not args.pair:
        return DEFAULT_PAIRS
    pairs = []
    for p in args.pair:
        if len(p) != 4:
            raise SystemExit("--pair needs NAME Q4 Q3 FEATURES")
        pairs.append(tuple(p))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=4, action="append", metavar=("NAME", "Q4", "Q3", "FEATURES"))
    ap.add_argument("--model", choices=["ridge", "mlp", "both"], default="both")
    ap.add_argument("--l2", default="0.1,0.3,1,3,10,30,100")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--mlp-epochs", type=int, default=800)
    ap.add_argument("--mlp-seeds", default="7,17,27")
    ap.add_argument("--prior", type=float, default=2.3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    pairs = parse_pairs(args)
    delta_bpw = TIER_BPW["Q4_K"] - TIER_BPW["Q3_K"]
    l2s = [float(x) for x in args.l2.split(",") if x.strip()]
    seeds = [int(x) for x in args.mlp_seeds.split(",") if x.strip()]

    data = {}
    for name, q4, q3, feat in pairs:
        units, skipped = load_pairs(q4, q3, "damage_kld")
        X, y, w, tags, missing = unit_features(units, feat)
        data[name] = {"X": X, "y": y, "w": w, "tags": tags,
                      "skipped": skipped, "missing": missing,
                      "q4": q4, "q3": q3, "features": feat}
        print(f"{name}: units={len(y)} skipped={skipped} missing_features={len(missing)} "
              f"alpha_mean={np.average(y, weights=w):.3f}", flush=True)

    report = {"delta_bpw": delta_bpw, "prior": args.prior, "folds": []}
    names = list(data)
    for test in names:
        train_names = [n for n in names if n != test]
        Xtr = np.vstack([data[n]["X"] for n in train_names])
        ytr = np.concatenate([data[n]["y"] for n in train_names])
        wtr = np.concatenate([data[n]["w"] for n in train_names])
        Xte, yte, wte = data[test]["X"], data[test]["y"], data[test]["w"]
        const = float(np.average(ytr, weights=wtr))
        rows = []
        rows.append(evaluate("const_train", np.full_like(yte, const), yte, wte))
        rows.append(evaluate(f"prior_{args.prior:g}", np.full_like(yte, args.prior), yte, wte))

        if args.model in ("ridge", "both"):
            best_l2, cv = cv_l2(Xtr, ytr, wtr, l2s, args.cv_folds, args.seed)
            m = fit_ridge(Xtr, ytr, wtr, best_l2)
            pred = predict_ridge(m, Xte)
            r = evaluate("ridge", pred, yte, wte)
            r["l2"] = best_l2
            r["cv"] = cv
            rows.append(r)

        if args.model in ("mlp", "both"):
            preds = []
            for seed in seeds:
                m = fit_mlp(Xtr, ytr, wtr, seed, args.mlp_epochs)
                preds.append(predict_mlp(m, Xte))
            pred = np.mean(preds, axis=0)
            r = evaluate("mlp", pred, yte, wte)
            r["seeds"] = seeds
            rows.append(r)

        print(f"\nheld out {test} (train {train_names}):", flush=True)
        for r in rows:
            rho = f"{r['spearman']:+.3f}" if r["spearman"] is not None else "n/a"
            print(f"  {r['name']:12s} wMAE={r['wmae']:.3f} "
                  f"MAE={r['mae']:.3f} rho={rho}", flush=True)
        report["folds"].append({"test": test, "train": train_names, "rows": rows})

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
