"""Shared grouping/pooling for the Gnom v5.3.2 policy path.

One implementation of allocator-group enumeration and unit-feature
pooling, used by the teacher-map generator, the policy trainer and
the policy predictor — train/serve skew is impossible by construction.
The pooling transform mirrors scripts/predict_netpred.py exactly
(weight-stat centering, timp z-score in-model, logN median shift).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gnom
from classifier import K_QUANTS, _prepare_pool, _size_mib, build_groups
from imatrix_reader import build_importance_table, detect_tied_groups, read_imatrix
from llama_inspect import read_model


def allocator_groups(model_path, imatrix_path):
    """Allocator groups (free-pins pool) with unit tags.

    Returns (groups, model, imp_table, tied_groups, prep) where groups
    excludes all-F32-forced groups (norms/biases — binary law, handled
    by the projection, not the policy)."""
    model = read_model(model_path)
    im = read_imatrix(imatrix_path)
    imp = build_importance_table(im, model)
    tied = detect_tied_groups(im)
    prep = _prepare_pool(imp, model, free_pins=True, pin_small=0,
                         legacy_1d=False)
    reg = build_groups(tied, prep["pool_names"], prep["ne_map"],
                       prep["padded_ne_map"], prep["f32_map"])
    groups = []
    for gid in sorted(reg):
        names, ne, pne, gf32 = reg[gid]
        if gf32:
            continue
        groups.append({
            "tag": gnom.group_tag(names),
            "tensors": list(names),
            "ne": int(ne),
            "padded_ne": int(pne),
        })
    return groups, model, imp, tied, prep


def size_of(assignments, prep):
    """Exact classifier accounting (MiB) for a tensor->tier map."""
    tot = 0.0
    for n, t in assignments.items():
        pne = prep["padded_ne_map"].get(n, prep["ne_map"].get(n, 0))
        ne = prep["ne_map"].get(n, 0)
        tot += _size_mib(t, pne if t in K_QUANTS else ne,
                         prep["f32_map"].get(n, False))
    return tot


def pooled_features(features_path, groups):
    """Per-unit pooled feature rows (raw width, no bpw append).

    Mirrors predict_netpred: tensors missing from the feature file are
    skipped within the unit mean; a unit with no present tensors gets
    a zero row (present count 0 — callers should refuse those)."""
    z = np.load(features_path, allow_pickle=True)
    X0 = np.asarray(z["X"], dtype=np.float64)
    names = [str(n) for n in z["names"]]
    row = {n: i for i, n in enumerate(names)}
    tmu = float(z["timp_mean"][0]) if "timp_mean" in z else 0.0
    tsd = float(z["timp_std"][0]) if "timp_std" in z else 1.0
    lmed = float(z["logN_med"][0]) if "logN_med" in z else 0.0
    wmed = np.median(X0[:, 12:16], axis=0) if X0.shape[1] >= 16 else None
    rows, present = [], []
    for g in groups:
        idx = [row[n] for n in g["tensors"] if n in row]
        present.append(len(idx))
        if not idx:
            rows.append(np.zeros(X0.shape[1]))
            continue
        A = X0[idx]
        if wmed is not None:
            A = A.copy()
            A[:, 12:16] -= wmed
        r = A.mean(axis=0)
        r[8] = (A[:, 8].mean() - tmu) / (tsd + 1e-12)
        r[9] = (A[:, 9].max() - tmu) / (tsd + 1e-12)
        r[7] = A[:, 7].mean() - lmed
        rows.append(r)
    return np.array(rows), present, z
