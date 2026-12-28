#!/usr/bin/env python3
"""Trunk .npz -> netpred.json: per-unit predicted damage for one model.

DEPRECATED for new work: use scripts/predict_netpred.py (safetensors/np​z
k-fold artifacts via load_gnom). This path remains for old single-trunk
.npz artifacts only.

Unit features are aggregated EXACTLY like gnom/train_gnom.py load_pool_multi
(same w-centering on the model's own median, same timp z-score stats from
the model's own features file, same logN median), and keys use the
consumer's unit_tag rule (experimental._group_netdmg_z), so prediction
keys and allocator lookups agree by construction.

The reference tier (base/drop bpw) is a model-wide constant the consumer
z-scores away; pass the tier the build targets. Trunk input width must
match (trunk trained with --tail-feats needs --with-tail-feats here).

    predict_net.py --trunk gnom/models/v4_tz.npz
                   --features gnom/features/spark4b.npz
                   --model $MERNIK_DATA_ROOT/Downloads/Spark-X2.5-4B.gguf
                   --imatrix $MERNIK_DATA_ROOT/Downloads/Spark-X2.5-4B-imatrix.gguf
                   --base-bpw 5.5 --drop-bpw 4.5
                   --out models/netpred_spark4b.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llama_inspect import read_model
from imatrix_reader import (read_imatrix, build_importance_table,
                            detect_tied_groups)
from classifier import build_groups
from constants import get_tensor_type, EMBD_PIN_TYPES, ROUTER_PIN_TYPES
from tinynet import forward


def unit_tag(names):
    blk = [n.replace(".weight", "").split(".")[-1] + "@" + n.split(".")[1]
           for n in names if n.startswith("blk.")]
    if blk:
        return "+".join(blk)
    return "+".join(n.replace(".weight", "") for n in names) or "global"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", required=True, help="saved trunk .npz")
    ap.add_argument("--features", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--base-bpw", type=float, default=5.5)
    ap.add_argument("--drop-bpw", type=float, default=4.5)
    ap.add_argument("--with-tail-feats", action="store_true",
                    help="trunk was trained with --tail-feats; rebuild the "
                         "same 4 extra columns")
    ap.add_argument("--no-w-center", action="store_true",
                    help="keep raw (uncentered) weight-stat columns")
    ap.add_argument("--mask-timp", action="store_true",
                    help="zero the imatrix-derived columns (must match a "
                         "--mask-timp trunk)")
    ap.add_argument("--namefeats", choices=["off", "hash"], default="off",
                    help="rebuild hash-identity columns (must match trunk)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t = np.load(args.trunk)
    dims = [int(x) for x in t["dims"]]
    n_layers_tr = (len([k for k in t.files if k.endswith("W")]))
    ps = [{"W": t[f"p{i}W"], "b": t[f"p{i}b"]} for i in range(n_layers_tr)]
    xmu, xsd = t["xmu"], t["xsd"]
    ymu, ysd = float(t["ymu"]), float(t["ysd"])
    metric = str(t["metric"]) if "metric" in t else "?"
    print(f"trunk: dims={dims} metric={metric}", flush=True)

    z = np.load(args.features, allow_pickle=True)
    X0 = np.asarray(z["X"], dtype=np.float64)
    names = [str(n) for n in z["names"]]
    tmu = float(z["timp_mean"][0]) if "timp_mean" in z else 0.0
    tsd = float(z["timp_std"][0]) if "timp_std" in z else 1.0
    lmed = float(z["logN_med"][0]) if "logN_med" in z else 0.0
    row = {n: i for i, n in enumerate(names)}
    wmed = (np.median(X0[:, 12:16], axis=0)
            if not args.no_w_center and X0.shape[1] >= 16 else None)
    print(f"features: {len(names)} tensors, w_center={wmed is not None}",
          flush=True)

    # unit partition: identical to the sweep's group path
    model = read_model(args.model)
    im = read_imatrix(args.imatrix)
    tg = detect_tied_groups(im)
    imp_table = build_importance_table(im, model)
    ne_map = {k: v["n_elements"] for k, v in model.get("tensors", {}).items()}
    for tname, info in imp_table.items():
        if tname not in ne_map:
            ne_map[tname] = info["n_elements"]
    pool = set(ne_map.keys())
    for pin in (ROUTER_PIN_TYPES,):  # embd included: global unit predicted when features carry it
        pool = {n for n in pool
                if imp_table.get(n, {}).get("type",
                                            get_tensor_type(n)) not in pin}
    pool = {n for n in pool if "norm" not in n}
    groups = build_groups(tg, pool, ne_map, dict(ne_map))
    units = [g for _, (g, _, _, *_) in sorted(groups.items())]
    print(f"units: {len(units)}", flush=True)

    # rows missing from the features file are skipped LOUDLY (same rule as
    # the trainer's mapping check: predict only what the files cover)
    rows, tags, skipped = [], [], 0
    for u in units:
        have = [n for n in u if n in row]
        if not have:
            skipped += 1
            continue
        A = X0[[row[n] for n in have]]
        if wmed is not None:
            A = A.copy()
            A[:, 12:16] -= wmed
        g = A.mean(axis=0)
        g[8] = (A[:, 8].mean() - tmu) / (tsd + 1e-12)
        g[9] = (A[:, 9].max() - tmu) / (tsd + 1e-12)
        g[7] = A[:, 7].mean() - lmed
        rows.append(np.concatenate([g, [args.base_bpw, args.drop_bpw]]))
        tags.append(unit_tag(u))
    X = np.array(rows, dtype=np.float64)
    if args.mask_timp:
        X[:, [8, 9, 11]] = 0.0
    if args.namefeats == "hash":
        import hashlib as _hl
        buckets = [_hl.md5(t.encode()).digest()[0] % 16 for t in tags]
        extra = np.zeros((X.shape[0], 16))
        extra[np.arange(X.shape[0]), buckets] = 1.0
        X = np.concatenate([X[:, :16], extra, X[:, 16:]], axis=1)
    if args.with_tail_feats:
        d = X[:, -2]
        attn = X[:, 0:3].sum(axis=1)
        extra = np.stack([d * X[:, 8], d * X[:, 9], d * X[:, 11],
                          d * attn], axis=1)
        X = np.concatenate([X, extra], axis=1)
    if X.shape[1] != dims[0]:
        print(f"WIDTH MISMATCH: features give {X.shape[1]}, trunk wants "
              f"{dims[0]} — refusing (forgot --with-tail-feats?)",
              flush=True)
        sys.exit(1)
    Xs = (X - xmu) / xsd
    acts, _ = forward(ps, Xs, activation="mish")
    pred = acts[-1].ravel() * ysd + ymu
    out = {}
    for tag, p in zip(tags, pred):
        out[tag] = float(p)  # later units overwrite same-named "global"
    n_col = sum(1 for k in out if k == "global")
    print(f"predicted {len(out)} keys ({len(tags)} units, skipped={skipped}, "
          f"global-collisions={max(0, len(tags) - len(out))})", flush=True)
    _ = n_col
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
