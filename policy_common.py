"""Shared grouping/pooling for the Gnom v5.3.2 policy path.

One implementation of allocator-group enumeration and unit-feature
pooling, used by the teacher-map generator, the policy trainer and
the policy predictor — train/serve skew is impossible by construction.
The pooling transform mirrors scripts/predict_netpred.py exactly
(weight-stat centering, timp z-score in-model, logN median shift).
"""
import json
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


# --- measured damage curves (LOMO v1 / SOOM regret accounting) ---
from constants import TIER_BPW as _TIER_BPW  # noqa: E402

BPW_EXTRA = {"Q3_K": 3.4375, "Q2_K": 2.625, "F32": 32.0}


def tier_bpw(tier):
    return _TIER_BPW.get(tier, BPW_EXTRA.get(tier))


def curve_damage(points, tier):
    """Measured damage of dropping a unit to `tier` from the Q5_K base.

    points: {tier: damage_kld} measured legs. Curve model (documented
    assumption): (Q5_K, 0) anchor + measured points, log-linear in
    bpw between points, linear extrapolation in log-space below the
    lowest point (capped at 50x the largest measured point). Tiers
    above Q5 extrapolate negatively (benefit) — regret grids cap at
    Q5_K so this is only a guard."""
    if tier == "Q5_K" or not points:
        return 0.0
    d4 = points.get("Q4_K")
    pts = [(5.5, 0.0)] + sorted(
        ((tier_bpw(t), max(float(v), 1e-9)) for t, v in points.items()
         if tier_bpw(t) is not None and t != "Q5_K"),
        key=lambda p: -p[0])
    b = tier_bpw(tier)
    if b is None:
        return float("nan")
    if b >= pts[0][0]:
        if d4 is None:
            return 0.0
        return -max(float(d4), 0.0) * (b - 5.5)
    for (b1, d1), (b2, d2) in zip(pts, pts[1:]):
        if b2 <= b <= b1:
            if d1 <= 0:
                return d2 * (b1 - b) / max(b1 - b2, 1e-9) if b1 > b2 else d2
            return float(np.exp(np.interp(b, [b2, b1],
                                          [np.log(d2), np.log(d1)])))
    # below the lowest measured point: extrapolate last segment
    (b1, d1), (b2, d2) = pts[-2], pts[-1]
    if d1 <= 0 or d2 <= 0 or b1 == b2:
        return float(d2)
    slope = (np.log(d2) - np.log(d1)) / (b2 - b1)
    cap = max(v for _, v in pts) * 50.0
    return float(min(np.exp(np.log(d2) + slope * (b - b2)), cap))


def load_measured_points(files_by_tier):
    """{unit: {tier: damage}} from {drop_tier: path | [paths]} legs."""
    out = {}
    for tier, paths in files_by_tier.items():
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        for path in paths:
            with open(path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if d.get("unit") == "BASELINE" \
                            or d.get("damage_kld") is None:
                        continue
                    out.setdefault(d["unit"], {})[tier] = \
                        float(d["damage_kld"])
    return out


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
