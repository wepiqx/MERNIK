#!/usr/bin/env python3
"""Strict leave-one-MODEL-out exam: train on 2 models, test on the 3rd
unseen — all rows of the held-out model dropped.

Contrast with train_gnom.py's default --units exam (leave-one-FILE-out):
files of the same model share unit tags, so the trunk can memorize unit
identity and pass on that (namefeats probe 2026-10-17: identity columns
raise rank LOMO to 0.696 within-model while cross-model LOMO stays 0.26).
The strict exam is the one that answers "does this transfer to a new model?".

    strict_lomo.py --pool gnom/pool_rl.json [--metric damage_kld] [--target-z]

Reports: per-variant mean Spearman on the held-out model, MDE, and the
timp_sum baseline (the must-beat reference).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnom.train_gnom import (load_pool_multi, spearman, init_params, train,
                              forward, standardize, mde_rho, mde_lomo)
from tinynet import fit_mixed, moe_train_shared, moe_predict_shared


def fold_exam(variant, Xtr, ytr, Xva, yva, dims, seed=7):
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
    ap.add_argument("--metric", default="damage_kld")
    ap.add_argument("--target-z", action="store_true",
                    help="z-score the target within each pool file")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    X, Y, models, gtags, stats = load_pool_multi(
        args.pool, [args.metric], force_metric=True, strict_map=True)
    y = Y[:, 0]
    models = np.asarray(models)
    uniq = sorted(set(models.tolist()))
    print(f"pool={args.pool} metric={args.metric} n={len(y)} files={uniq}")
    print(f"mapping: {stats['mapped']}/{stats['units']} units, "
          f"{stats['tensors'] - stats['missing']}/{stats['tensors']} tensors")

    if args.target_z:
        for m in uniq:
            msk = models == m
            yy = y[msk]
            y[msk] = (yy - yy.mean()) / (yy.std() + 1e-12)
        print("target-z ON (per file)")

    # group by MODEL (strip the tier suffix): the exam is cross-model
    def model_of(tag):
        return tag.rsplit("_", 1)[0]  # rl17_q4 -> rl17

    models_m = np.array([model_of(t) for t in models])
    uniq_m = sorted(set(models_m.tolist()))
    dims = [X.shape[1], 8, 4, 1]
    print(f"\n=== strict leave-one-MODEL-out over {uniq_m} ===")
    for variant in ("trunk", "modelbias", "moeshared", "timp"):
        rhos, ns = [], []
        for m in uniq_m:
            va = models_m == m
            tr = ~va
            if va.sum() < 5 or tr.sum() < 5:
                continue
            if variant == "timp":
                r = spearman(X[va, 8], y[va])
            else:
                p = fold_exam(variant, X[tr], y[tr], X[va], y[va], dims,
                              args.seed)
                r = spearman(p, y[va])
            rhos.append(r)
            ns.append(int(va.sum()))
            print(f"  {variant:10s} held-out={m:10s} rho={r:.3f} "
                  f"(n_va={int(va.sum())}, n_tr={int(tr.sum())})")
        if rhos:
            print(f"  {variant:10s} MEAN LOMO={np.mean(rhos):.3f} "
                  f"(MDE~{mde_lomo(ns):.3f})")


if __name__ == "__main__":
    main()
