#!/usr/bin/env python3
"""Train the Gnom v5.3.2 policy net (hybrid allocation-map model).

Inputs per (unit, budget) row: pooled v54 unit features (36, via
policy_common — same transform as inference) + budget features
[budget_ratio, log10(budget_mib), log10(padded_ne)].
Heads: tier classification (teacher allocation) + damage_kld
regression (measured, masked where unmeasured) + auxiliary heads for
the other measured fidelity metrics (damage_kld_max/median,
damage_dp_rms, damage_same_top). The damage_kld head stays the single
scalar used by policy_predict.project()'s repair ordering; the auxiliary
heads are multi-task supervision that shapes the shared trunk. One
pooled net for all families; --holdout-family trains a leave-one-family-
out artifact for the exam.

    python scripts/train_policy_gnom.py \
        --teacher 'policy-teacher/teacher_maps*.jsonl' \
        --pool gnom/pool_fracture_v532.json \
        --out gnom/artifacts/candidates/gnom_policy_v532.safetensors
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from constants import TIER_ORDER
from policy_common import pooled_features

BUDGET_COLS = ["budget_ratio", "log10_budget_mib", "log10_padded_ne"]


def load_teacher(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True,
                    help="teacher jsonl path or glob (comma-separable)")
    ap.add_argument("--pool", default="gnom/pool_fracture_v532.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-family", default="")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hidden", type=int, default=128)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    tpaths = []
    for pat in args.teacher.split(","):
        tpaths += sorted(glob.glob(pat.strip()))
    if not tpaths:
        raise SystemExit(f"no teacher files matched: {args.teacher}")
    trows = load_teacher(tpaths)
    print(f"teacher rows: {len(trows)} from {tpaths}", flush=True)

    # family -> features path (from pool specs; all specs of a family
    # share one v54 features file by construction of make_v532_pool)
    specs = json.load(open(args.pool))
    feat_by_fam = {}
    for sp in specs:
        fam = sp.get("family") or sp["model"].rsplit("_", 1)[0]
        feat_by_fam.setdefault(fam, set()).add(sp["features"])
    feat_by_fam = {k: sorted(v)[0] for k, v in feat_by_fam.items()
                   if len(v) == 1}
    print(f"features by family: {feat_by_fam}", flush=True)

    # Auxiliary measured metrics live in the label files (not in teacher
    # rows); join them per (family, unit). Unit-level values are broadcast
    # across budget rows exactly like damage_kld.
    METRIC_KEYS = ["damage_kld_max", "damage_kld_median",
                   "damage_dp_rms", "damage_same_top"]

    def _resolve_label_path(p):
        if "${MERNIK_DATA_ROOT}" not in p:
            return p
        root = os.environ.get("MERNIK_DATA_ROOT", "")
        cand = p.replace("${MERNIK_DATA_ROOT}", root) if root else ""
        if cand and os.path.exists(cand):
            return cand
        return p.replace("${MERNIK_DATA_ROOT}", "/mnt/Vsio")

    fam_metrics = {}
    for sp in specs:
        fam0 = sp.get("family") or sp["model"].rsplit("_", 1)[0]
        lp = _resolve_label_path(sp["labels"])
        if not os.path.exists(lp):
            print(f"  WARN metrics labels missing for {fam0}: {lp}",
                  flush=True)
            continue
        fm = fam_metrics.setdefault(fam0, {})
        with open(lp) as lf:
            for line in lf:
                if not line.strip():
                    continue
                d = json.loads(line)
                u = d.get("unit")
                if not u or u == "BASELINE":
                    continue
                rec = fm.setdefault(u, {})
                for mk in METRIC_KEYS:
                    v = d.get(mk)
                    if isinstance(v, (int, float)) and np.isfinite(v) \
                            and mk not in rec:
                        rec[mk] = float(v)
    cov = {f: sum(1 for u in m for k in METRIC_KEYS if k in m[u])
           for f, m in fam_metrics.items()}
    print(f"aux metric cells by family: {cov}", flush=True)

    fams = sorted({r["family"] for r in trows})
    classes = [t for t in TIER_ORDER if any(r["tier"] == t for r in trows)]
    extra = sorted({r["tier"] for r in trows} - set(classes) - {None, "F32"})
    classes += extra
    cls_idx = {t: i for i, t in enumerate(classes)}
    print(f"families={fams} classes={classes}", flush=True)

    # per-family unit groups + pooled features (36 raw cols)
    unit_X, feat_names = {}, None
    bf16_raw = {}
    for fam in fams:
        units = {}
        for r in trows:
            if r["family"] == fam:
                units[r["unit"]] = r["tensors"]
        groups = [{"tag": u, "tensors": ts} for u, ts in sorted(units.items())]
        X, present, z = pooled_features(feat_by_fam[fam], groups)
        if feat_names is None:
            feat_names = [str(x) for x in z["feature_names"]]
        assert [str(x) for x in z["feature_names"]] == feat_names, fam
        zero = [groups[i]["tag"] for i, p in enumerate(present) if p == 0]
        if zero:
            print(f"  WARN {fam}: units with no feature rows: {zero[:5]}",
                  flush=True)
        for g, x in zip(groups, X):
            unit_X[(fam, g["tag"])] = x
        pne = {}
        for r in trows:
            if r["family"] == fam:
                pne[r["unit"]] = r["padded_ne"]
        bf16_raw[fam] = sum(pne.values()) * 2.0 / 1048576.0
    print(f"bf16 raw MiB (padded sum): "
          f"{ {k: round(v) for k, v in bf16_raw.items()} }", flush=True)

    Xl, yt, yd, ym, keys = [], [], [], [], []
    for r in trows:
        if r["tier"] is None or r["tier"] == "F32" or r["tier"] not in cls_idx:
            continue
        if args.holdout_family and r["family"] == args.holdout_family:
            continue
        x = unit_X[(r["family"], r["unit"])]
        ratio = r["budget_mib"] / bf16_raw[r["family"]]
        Xl.append(np.concatenate([x, [ratio, np.log10(max(r["budget_mib"], 1.0)),
                                      np.log10(r["padded_ne"] + 1)]]))
        yt.append(cls_idx[r["tier"]])
        yd.append(np.nan if r["damage_kld"] is None else r["damage_kld"])
        mv = fam_metrics.get(r["family"], {}).get(r["unit"], {})
        ym.append([mv.get(mk, np.nan) for mk in METRIC_KEYS])
        keys.append((r["family"], r["unit"]))
    X = np.array(Xl)
    yt = np.array(yt)
    yd = np.array(yd, dtype=np.float64)
    ym = np.array(ym, dtype=np.float64)
    print(f"dataset: {X.shape[0]} rows x {X.shape[1]}, "
          f"damage coverage {np.sum(~np.isnan(yd))}/{len(yd)}", flush=True)

    # group split by (family, unit): no unit leakage across budgets
    uniq = sorted(set(keys))
    rng.shuffle(uniq)
    val_keys = set(uniq[:max(1, len(uniq) // 7)])
    va = np.array([k in val_keys for k in keys])
    tr = ~va
    mu = X[tr].mean(axis=0)
    sd = np.maximum(X[tr].std(axis=0), 1e-4)
    Xs = np.clip((X - mu) / sd, -10.0, 10.0)
    dmu = float(np.nanmean(yd[tr]))
    dsd = float(np.nanstd(yd[tr])) + 1e-12
    ydz = np.where(np.isnan(yd), 0.0, (yd - dmu) / dsd)
    dmask = ~np.isnan(yd)

    # Per-aux-metric standardization (stats from train rows), NaN-masked.
    n_met = len(METRIC_KEYS)
    mmu = [0.0] * n_met
    msd = [1.0] * n_met
    ymz = np.zeros_like(ym)
    mmask = np.zeros_like(ym, dtype=bool)
    for j in range(n_met):
        col = ym[:, j]
        have = ~np.isnan(col)
        mmask[:, j] = have
        if have[tr].any():
            mmu[j] = float(np.nanmean(col[tr]))
            msd[j] = float(np.nanstd(col[tr])) + 1e-12
        ymz[:, j] = np.where(have, (col - mmu[j]) / msd[j], 0.0)

    dev = "cpu"
    net = nn.Sequential(
        nn.Linear(X.shape[1], args.hidden), nn.Mish(), nn.Dropout(0.1),
        nn.Linear(args.hidden, args.hidden), nn.Mish(), nn.Dropout(0.1),
    )
    head_t = nn.Linear(args.hidden, len(classes))
    head_d = nn.Linear(args.hidden, 1)
    head_m = nn.Linear(args.hidden, n_met)

    freq = np.bincount(yt[tr], minlength=len(classes)).astype(np.float64)
    cw = (1.0 / np.maximum(freq, 1)) ** 0.5
    cw = cw / cw.mean()
    print(f"class weights: {dict(zip(classes, np.round(cw, 2)))}", flush=True)

    opt = torch.optim.AdamW(
        list(net.parameters()) + list(head_t.parameters())
        + list(head_d.parameters()) + list(head_m.parameters()),
        lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    Xt = torch.tensor(Xs, dtype=torch.float32)
    yt_t = torch.tensor(yt, dtype=torch.long)
    yd_t = torch.tensor(ydz, dtype=torch.float32)
    dm_t = torch.tensor(dmask)
    ym_t = torch.tensor(ymz, dtype=torch.float32)
    mm_t = torch.tensor(mmask)
    w_t = torch.tensor(cw, dtype=torch.float32)
    n = len(Xt)
    for ep in range(args.epochs):
        net.train(); head_t.train(); head_d.train(); head_m.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            h = net(Xt[idx])
            lt = nn.functional.cross_entropy(head_t(h), yt_t[idx], weight=w_t)
            ld = nn.functional.smooth_l1_loss(
                head_d(h).squeeze(-1)[dm_t[idx]], yd_t[idx][dm_t[idx]])
            lm = h.new_zeros(())
            ncol = 0
            pm_all = head_m(h)
            for j in range(n_met):
                sel = mm_t[idx, j]
                if sel.any():
                    lm = lm + nn.functional.smooth_l1_loss(
                        pm_all[sel, j], ym_t[idx, j][sel])
                    ncol += 1
            if ncol:
                lm = lm / ncol
            loss = lt + 0.5 * ld + 0.5 * lm
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        if (ep + 1) % 40 == 0 or ep == 0:
            print(f"  epoch {ep + 1}/{args.epochs} loss={tot / n:.4f}",
                  flush=True)

    net.eval(); head_t.eval(); head_d.eval(); head_m.eval()
    with torch.no_grad():
        h = net(Xt)
        pt = head_t(h).argmax(1).numpy()
        pd = head_d(h).squeeze(-1).numpy() * dsd + dmu
        pm = head_m(h).numpy() * np.array(msd) + np.array(mmu)
    acc_tr = float((pt[tr] == yt[tr]).mean())
    acc_va = float((pt[va] == yt[va]).mean()) if va.any() else float("nan")
    # spearman on val damage rows
    m = va & dmask
    if m.sum() > 10:
        from scipy.stats import spearmanr
        rho = float(spearmanr(pd[m], yd[m]).statistic)
    else:
        rho = float("nan")
    print(f"tier acc train={acc_tr:.3f} val(unseen units)={acc_va:.3f} "
          f"damage spearman val={rho:.3f} (n={int(m.sum())})", flush=True)
    from scipy.stats import spearmanr
    for j, mk in enumerate(METRIC_KEYS):
        mm = va & mmask[:, j]
        if mm.sum() > 10:
            rho_m = float(spearmanr(pm[mm, j], ym[mm, j]).statistic)
        else:
            rho_m = float("nan")
        print(f"  aux {mk:20s} spearman val={rho_m:.3f} "
              f"(n={int(mm.sum())})", flush=True)
    embd_idx = [i for i, k in enumerate(keys) if k[1] in ("token_embd", "output")]
    if embd_idx:
        ea = float((pt[embd_idx] == yt[embd_idx]).mean())
        print(f"embd/output tier acc (all rows): {ea:.3f} "
              f"n={len(embd_idx)}", flush=True)
        for i in embd_idx[:4]:
            print(f"  {keys[i]} true={classes[yt[i]]} pred={classes[pt[i]]} "
                  f"dmg measured={yd[i]:.5f} pred={pd[i]:.5f}", flush=True)

    sd_out = {}
    for name, p in net.named_parameters():
        sd_out[f"trunk/{name}"] = p.detach().clone()
    for name, p in head_t.named_parameters():
        sd_out[f"head_tier/{name}"] = p.detach().clone()
    for name, p in head_d.named_parameters():
        sd_out[f"head_dmg/{name}"] = p.detach().clone()
    for name, p in head_m.named_parameters():
        sd_out[f"head_metrics/{name}"] = p.detach().clone()
    meta = {
        "schema": "MERNIK.gnom.policy.v533",
        "classes": classes,
        "feature_order": feat_names + BUDGET_COLS,
        "input_mu": [float(v) for v in mu],
        "input_sd": [float(v) for v in sd],
        "dmg_mu": dmu, "dmg_sd": dsd,
        "metric_names": METRIC_KEYS,
        "metric_mu": [float(v) for v in mmu],
        "metric_sd": [float(v) for v in msd],
        "families": [f for f in fams if f != args.holdout_family],
        "holdout_family": args.holdout_family or None,
        "hidden": args.hidden, "epochs": args.epochs, "seed": args.seed,
        "val_tier_acc": acc_va, "val_damage_spearman": rho,
    }
    save_file(sd_out, args.out, metadata={"meta": json.dumps(meta)})
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
