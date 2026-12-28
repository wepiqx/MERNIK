#!/usr/bin/env python3
"""Generate a model-specific netpred.json from a safetensors Gnom artifact.

Zero-shot path (docs/gnom.md): build per-tensor features with
gnom/build_features.py, aggregate to tied units exactly like
gnom/predict_net.py (w-centering, timp z-score, logN centering,
[base_bpw, drop_bpw] appended), then run the shipped k-fold artifact's
nets via load_gnom.predict. Output keys are allocator unit tags.

Example (MiniCPM5-15B-A2.5B-Unbound):
    predict_netpred.py \
      --artifact gnom/artifacts/candidates/gnom_kfold_v53_2026-11-12.safetensors \
      --family ling_moe \
      --features <work>/features_unbound_v53.npz \
      --model <model-BF16.gguf> --imatrix <model-imatrix.gguf> \
      --base-bpw 5.5 --drop-bpw 4.5 --out <work>/netpred_unbound_v531_lingmoe.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import load_gnom
from llama_inspect import read_model
from imatrix_reader import read_imatrix, build_importance_table, detect_tied_groups
from classifier import build_groups
from constants import get_tensor_type, EMBD_PIN_TYPES, ROUTER_PIN_TYPES


def unit_tag(names):
    blk = [n.replace(".weight", "").split(".")[-1] + "@" + n.split(".")[1]
           for n in names if n.startswith("blk.")]
    if blk:
        return "+".join(blk)
    return "+".join(n.replace(".weight", "") for n in names) or "global"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="gnom safetensors artifact")
    ap.add_argument("--family", required=True, help="family in artifact (see load_gnom.families)")
    ap.add_argument("--features", required=True, help="features .npz from gnom/build_features.py")
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--base-bpw", type=float, default=5.5)
    ap.add_argument("--drop-bpw", type=float, default=4.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.artifact.endswith(".npz"):
        # k-fold trunk ensemble stored as npz with safetensors-style keys
        # (<fam>/f<fold>/mu|sd, <fam>/f<fold>/s<seed>/W<i>): infer nets meta.
        import re as _re
        _z = np.load(args.artifact)
        st = {k: _z[k] for k in _z.files}
        _seeds = sorted({int(m.group(1)) for k in st
                         for m in [_re.match(rf"{args.family}/f\d+/s(\d+)/W1$", k)] if m})
        _folds = len([k for k in st if _re.match(rf"{args.family}/f\d+/mu$", k)])
        _dims = []
        _i = 1
        while f"{args.family}/f0/s{_seeds[0]}/W{_i}" in st:
            _w = st[f"{args.family}/f0/s{_seeds[0]}/W{_i}"]
            if not _dims:
                _dims.append(int(_w.shape[0]))
            _dims.append(int(_w.shape[1]))
            _i += 1
        nets = {args.family: {"dims": ",".join(map(str, _dims)),
                              "folds": _folds, "seeds": _seeds}}
        meta = {}
        print(f"npz artifact: folds={_folds} seeds={_seeds} dims={_dims}", flush=True)
    else:
        st, nets, meta = load_gnom.load(args.artifact)
    fams = load_gnom.families(st, nets)
    if args.family not in fams:
        raise SystemExit(f"family {args.family!r} not in artifact; available: {fams}")
    dims = [int(v) for v in nets[args.family]["dims"].split(",")]
    print(f"artifact families={fams} fam={args.family} dims={dims}", flush=True)

    z = np.load(args.features, allow_pickle=True)
    X0 = np.asarray(z["X"], dtype=np.float64)
    names = [str(n) for n in z["names"]]
    tmu = float(z["timp_mean"][0]) if "timp_mean" in z else 0.0
    tsd = float(z["timp_std"][0]) if "timp_std" in z else 1.0
    lmed = float(z["logN_med"][0]) if "logN_med" in z else 0.0
    row = {n: i for i, n in enumerate(names)}
    wmed = np.median(X0[:, 12:16], axis=0) if X0.shape[1] >= 16 else None
    print(f"features: {len(names)} tensors x {X0.shape[1]}, w_center={wmed is not None}", flush=True)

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
                if imp_table.get(n, {}).get("type", get_tensor_type(n)) not in pin}
    pool = {n for n in pool if "norm" not in n}
    groups = build_groups(tg, pool, ne_map, dict(ne_map))
    units = [g for _, (g, _, _, *_) in sorted(groups.items())]
    print(f"units: {len(units)}", flush=True)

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
    if X.shape[1] != dims[0]:
        raise SystemExit(f"WIDTH MISMATCH: features give {X.shape[1]}, artifact wants {dims[0]}")

    pred = load_gnom.predict(st, nets, args.family, X)
    # unscale if the artifact carries per-family ymu/ysd
    ymu = st.get(f"{args.family}/ymu")
    ysd = st.get(f"{args.family}/ysd")
    if ymu is not None and ysd is not None:
        pred = pred * float(np.ravel(ysd)[0]) + float(np.ravel(ymu)[0])
        print("applied ymu/ysd unscaling", flush=True)
    out = {}
    for tag, p in zip(tags, pred):
        out[tag] = float(p)
    print(f"predicted {len(out)} keys ({len(tags)} units, skipped={skipped})", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
