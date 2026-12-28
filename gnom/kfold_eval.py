#!/usr/bin/env python3
"""Within-model k-fold CV for a single clean pool (no LOMO possible).

The random-split exam on one model leaves ~20% val (n=23 here) — MDE ~0.6,
useless for a feature A/B. k-fold (5x) gives every unit a held-out turn and
a mean Spearman with a real MDE.

Compares the CURRENT feature set against a truncated one (drop the last
k columns) so "did the new imatrix columns help?" is answered on the same
exam, same folds, same seeds.

    kfold_eval.py --pool gnom/pool_rl17.json --kfold 5 [--drop-cols 2]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnom.train_gnom import load_pool_multi, spearman, init_params, train, forward, standardize, mde_rho
from tinynet import fit_mixed, moe_train_shared, moe_predict_shared


def kfold(X, y, models, k, seed=7, groups=None):
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.permutation(len(y))
        return np.array_split(idx, k)
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups.tolist())))
    rng.shuffle(uniq)
    folds = [[] for _ in range(k)]
    counts = [0] * k
    for g in uniq:
        j = int(np.argmin(counts))
        idx = np.where(groups == g)[0]
        folds[j].extend(idx.tolist())
        counts[j] += len(idx)
    return [np.array(sorted(f), dtype=int) for f in folds]


def run_variant(variant, Xtr, ytr, Xva, yva, dims, seed):
    if variant == "trunk":
        ps = init_params(dims, seed=seed)
        Xs, _, _ = standardize(np.concatenate([Xtr, Xva]))
        w = np.abs(ytr) + 0.05 * np.abs(ytr).max()
        train(ps, Xs[:len(Xtr)], ytr, epochs=1500, log_every=1500,
              noise_std=0.05, sample_w=w, activation="mish", dropout=0.0,
              seed=seed)
        return forward(ps, Xs, "mish")[0][-1].ravel()[len(Xtr):]
    if variant == "modelbias":
        X = np.concatenate([Xtr, Xva])
        mp = fit_mixed(Xtr, ytr, np.zeros(len(ytr), dtype=int), 1, dims,
                       seed=seed, epochs=1500, log_every=1500)
        Xs = (X - mp["xmu"]) / mp["xsd"]
        base = forward(mp["trunk"], Xs, "mish")[0][-1].ravel() * mp["tsd"] + mp["tmu"]
        return base[len(Xtr):]
    if variant == "moeshared":
        exp = moe_train_shared(Xtr, ytr, seed=seed, epochs=1500)
        return moe_predict_shared(exp, np.concatenate([Xtr, Xva]))[len(Xtr):]
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--metric", default="damage_kld")
    ap.add_argument("--drop-cols", type=int, default=0,
                    help="compare X vs X[:, :-drop] (A/B of the new cols)")
    ap.add_argument("--drop-raw", default="",
                    help="comma-separated RAW feature indices to drop "
                         "(e.g. '16,17'); the trailing bpw columns are kept")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--target-z", action="store_true",
                    help="z-score the target within each pool file")
    args = ap.parse_args()

    X, Y, models, gtags, stats = load_pool_multi(
        args.pool, [args.metric], force_metric=True, strict_map=True)
    y = Y[:, 0]
    print(f"pool={args.pool} n={len(y)} X.shape={X.shape} "
          f"models={sorted(set(models.tolist()))}")
    print(f"mapping: {stats['mapped']}/{stats['units']} units")
    if args.target_z:
        for m in sorted(set(models.tolist())):
            msk = models == m
            yy = y[msk]
            y[msk] = (yy - yy.mean()) / (yy.std() + 1e-12)
        print("target-z ON (per file)")

    folds = kfold(X, y, models, args.kfold, args.seed, groups=gtags)
    n_raw = X.shape[1] - 2  # trailing two are base_bpw / drop_bpw
    drop_raw = [int(i) for i in args.drop_raw.split(",") if i.strip()]
    variants = []
    if drop_raw:
        keep = [i for i in range(n_raw) if i not in drop_raw]
        variants.append(("full", X))
        variants.append((f"no-raw{','.join(map(str, drop_raw))}",
                         X[:, keep + [n_raw, n_raw + 1]]))
    elif args.drop_cols:
        variants.append(("full", X))
        variants.append((f"no-last{args.drop_cols}", X[:, :-args.drop_cols]))
    else:
        variants.append(("full", X))
    for label, Xd in variants:
        dims = [Xd.shape[1], 8, 4, 1]
        print(f"\n=== features: {Xd.shape[1]} cols [{label}] ===")
        for variant in ("trunk", "modelbias", "moeshared"):
            rhos = []
            for i in range(args.kfold):
                va = folds[i]
                tr = np.concatenate([folds[j] for j in range(args.kfold) if j != i])
                p = run_variant(variant, Xd[tr], y[tr], Xd[va], y[va],
                                dims, args.seed)
                rhos.append(spearman(p, y[va]))
            m = float(np.mean(rhos))
            se = float(np.std(rhos, ddof=1) / np.sqrt(len(rhos)))
            mde = mde_rho(len(y) / args.kfold)
            print(f"  {variant:10s} kfold={m:.3f} +/- {se:.3f} "
                  f"(per-fold {[f'{r:.2f}' for r in rhos]}, "
                  f"single-fold MDE={mde:.3f})")


if __name__ == "__main__":
    main()
