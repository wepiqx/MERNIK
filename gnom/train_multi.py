#!/usr/bin/env python3
"""Multitask Gnom (operator's idea): ONE shared trunk, K KLD-family heads.

    train_multi.py --pool gnom/pool_v4.json [--metrics damage_kld,damage_kld_max,...]

Default heads: the 5-column KLD contract —
    damage_kld, damage_kld_max, damage_kld_median, damage_dp_rms,
    damage_same_top
The shared trunk must discover cross-column structure (max informs mean,
behavioral shift informs damage). Same protocol as train_gnom: random
split + LOMO (>=2 models) + timp baseline, MDE next to every verdict.

Null != 0: a column missing from a file (pre-5-column labels) or null in
a record (censored) is NaN — masked out of the loss and out of every
score, never imputed. Rows are keyed on damage_kld (the bar column).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_gnom import (KLD_COLUMNS, load_pool_multi, spearman, mde_rho,
                        mde_lomo)
from tinynet import init_params, train, forward, standardize


def score_col(P, Y, va, k):
    """Spearman on rows where column k is measured (NaN = not measured)."""
    m = ~np.isnan(Y[va, k])
    if m.sum() < 4:
        return float("nan"), 0
    return spearman(P[va][m, k], Y[va][m, k]), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="gnom/pool_v4.json")
    ap.add_argument("--metrics", default=",".join(KLD_COLUMNS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=1500)
    args = ap.parse_args()
    METRICS = [m.strip() for m in args.metrics.split(",") if m.strip()]

    X, Y, models, gtags, stats = load_pool_multi(
        args.pool, METRICS, force_metric=True, strict_map=True)
    models = np.asarray(models)
    cov = ", ".join(f"{m}={int((~np.isnan(Y[:, k])).sum())}/{len(Y)}"
                    for k, m in enumerate(METRICS))
    print(f"pooled: n={len(Y)} metrics={len(METRICS)} coverage: {cov}",
          flush=True)
    # per-column standardization on measured cells only (NaN-safe)
    mu = np.nanmean(Y, axis=0)
    sd = np.nanstd(Y, axis=0) + 1e-12
    Yn = (Y - mu) / sd
    uniq_m = sorted(set(models.tolist()))
    # three presentation scales: raw z for training, raw for scores.

    rng = np.random.default_rng(args.seed)
    uniq_g = sorted(set(gtags))
    gperm = rng.permutation(len(uniq_g))
    gtr = set(gperm[:max(2, len(uniq_g) * 4 // 5)])
    gidx = np.array([uniq_g.index(t) for t in gtags])
    tr = np.array([i for i in range(len(X)) if gidx[i] in gtr])
    va = np.array([i for i in range(len(X)) if gidx[i] not in gtr])
    print(f"split: train {len(tr)} / heldout {len(va)}", flush=True)
    DIMS = [X.shape[1], 8, 4, len(METRICS)]
    Xs, _, _ = standardize(X)

    def fit(tr_idx, seed):
        ps = init_params(DIMS, seed=seed)
        train(ps, Xs[tr_idx], Yn[tr_idx], epochs=args.epochs,
              log_every=args.epochs, noise_std=0.05, activation="mish",
              seed=seed)
        return ps

    ps = fit(tr, args.seed)
    P = forward(ps, Xs, "mish")[0][-1]
    print("--- heldout per-metric spearman ---", flush=True)
    for k, m in enumerate(METRICS):
        r, n = score_col(P, Y, va, k)
        tb = (spearman(X[va, 8][~np.isnan(Y[va, k])],
                       Y[va, k][~np.isnan(Y[va, k])]) if n >= 4 else float("nan"))
        print(f"  {m}: random={r:.3f} (MDE={mde_rho(n):.3f}, n={n}) "
              f"timp_base={tb:.3f}", flush=True)
    print("--- LOMO per-metric ---", flush=True)
    lomo = {k: [] for k in range(len(METRICS))}
    fold_n = {k: [] for k in range(len(METRICS))}
    tb_lomo = {k: [] for k in range(len(METRICS))}
    skip = {k: 0 for k in range(len(METRICS))}
    for mo in uniq_m:
        trm = np.where(models != mo)[0]
        vam = np.where(models == mo)[0]
        if len(vam) < 5 or len(trm) < 5:
            continue
        Pn = forward(fit(trm, args.seed), Xs, "mish")[0][-1]
        for k, m in enumerate(METRICS):
            # honest LOMO for a head needs LABELS for that head in the
            # fold's training half too (tail columns live in one file
            # today: without it the head is untrained, not "bad").
            n_tr = int((~np.isnan(Y[trm, k])).sum())
            if n_tr < 8:
                skip[k] += 1
                continue
            r, n = score_col(Pn, Y, vam, k)
            if n >= 4:
                lomo[k].append(r)
                fold_n[k].append(n)
                vmask = ~np.isnan(Y[vam, k])
                tb_lomo[k].append(spearman(X[vam, 8][vmask], Y[vam, k][vmask]))
    for k, m in enumerate(METRICS):
        extra = f" (fold trained on <8 labels skipped: {skip[k]})" if skip[k] else ""
        if lomo[k]:
            l = float(np.mean(lomo[k]))
            print(f"  {m}: LOMO={l:.3f} (MDE~{mde_lomo(fold_n[k]):.3f}, "
                  f"folds={fold_n[k]}) timp_LOMO={np.mean(tb_lomo[k]):.3f} "
                  f"(bar 0.45: {'PASS' if l >= 0.45 else 'FAIL'}){extra}",
                  flush=True)
        else:
            print(f"  {m}: LOMO=n/a (no fold had both train+test labels)"
                  f"{extra}", flush=True)


if __name__ == "__main__":
    main()
