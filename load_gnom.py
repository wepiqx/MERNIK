from __future__ import annotations

import json

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file


def _mish(x):
    return x * np.tanh(np.log1p(np.exp(np.clip(x, -30.0, 30.0))))


def _forward(ps, X):
    a = np.asarray(X, dtype=np.float64)
    n = len(ps)
    for i, p in enumerate(ps, 1):
        z = a @ p["W"] + p["b"]
        a = _mish(z) if i < n else z
    return a.ravel()


def load(path):
    st = load_file(path)
    with safe_open(path, framework="numpy") as f:
        meta = f.metadata()
    return st, json.loads(meta["nets"]), meta


def families(st, nets):
    return sorted(nets)


def _net(st, fam, prefix, seed, dims):
    return [{"W": st[f"{fam}/{prefix}s{seed}/W{i}"], "b": st[f"{fam}/{prefix}s{seed}/b{i}"]} for i in range(1, len(dims))]


def _scale(X, mu, sd):
    sd = np.asarray(sd, dtype=np.float64)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd


def predict(st, nets, fam, X):
    n = nets[fam]
    X = np.asarray(X, dtype=np.float64)
    dims = [int(v) for v in n["dims"].split(",")]
    preds = []
    if "folds" in n:
        for k in range(int(n["folds"])):
            Xs = _scale(X, st[f"{fam}/f{k}/mu"], st[f"{fam}/f{k}/sd"])
            for s in n["seeds"]:
                preds.append(_forward(_net(st, fam, f"f{k}/", s, dims), Xs))
    else:
        Xs = _scale(X, st[f"{fam}/mu"], st[f"{fam}/sd"])
        for s in n["seeds"]:
            preds.append(_forward(_net(st, fam, "", s, dims), Xs))
    return np.mean(preds, axis=0)
