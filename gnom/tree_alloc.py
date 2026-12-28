#!/usr/bin/env python3
"""CART allocator (operator's decision-tree idea): IF feature>X THEN tier.

Greedy MSE splits, max_depth 4, min_leaf 10. Same data, same protocol
(heldout split + LOMO) as train_gnom, so the numbers compare directly.
Rules print as plain IFs — auditable, no GPU, no black box.
"""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / 'gnom')))
from train_gnom import load_pool

FEAT_NAMES = ["onehot0", "onehot1", "onehot2", "onehot3", "onehot4", "onehot5",
              "layer", "logN", "timp_mean", "timp_max", "frag", "econc",
              "w0", "w1", "w2"]


class Node:
    __slots__ = ("feat", "thr", "left", "right", "val", "n")

    def __init__(self, feat=-1, thr=0.0, left=None, right=None, val=0.0, n=0):
        self.feat, self.thr, self.left, self.right, self.val, self.n = \
            feat, thr, left, right, val, n


def best_split(X, y, min_leaf=10):
    n, d = X.shape
    if n < 2 * min_leaf:
        return None
    base = float(np.var(y) * n)
    best = None
    for f in range(d):
        xs = X[:, f]
        order = np.argsort(xs, kind="stable")
        xs, ys = xs[order], y[order]
        # candidate thresholds between distinct values (subsampled)
        for k in range(min_leaf, n - min_leaf, max(1, n // 200)):
            if xs[k - 1] == xs[k]:
                continue
            vl, vr = ys[:k], ys[k:]
            gain = base - (float(np.var(vl) * k) + float(np.var(vr) * (n - k)))
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, f, (xs[k - 1] + xs[k]) / 2.0)
    return best


def grow(X, y, depth=0, max_depth=4, min_leaf=10):
    node = Node(val=float(y.mean()), n=len(y))
    if depth >= max_depth:
        return node
    sp = best_split(X, y, min_leaf)
    if sp is None:
        return node
    _, f, thr = sp
    m = X[:, f] <= thr
    if m.sum() < min_leaf or (~m).sum() < min_leaf:
        return node
    node.feat, node.thr = f, thr
    node.left = grow(X[m], y[m], depth + 1, max_depth, min_leaf)
    node.right = grow(X[~m], y[~m], depth + 1, max_depth, min_leaf)
    return node


def predict(node, X):
    out = np.zeros(len(X))
    for i, x in enumerate(X):
        nd = node
        while nd.left is not None:
            nd = nd.left if x[nd.feat] <= nd.thr else nd.right
        out[i] = nd.val
    return out


def show(node, depth=0):
    pad = "  " * depth
    if node.left is None:
        print(f"{pad}LEAF dmg={node.val:+.4f} (n={node.n})")
        return
    fn = FEAT_NAMES[node.feat] if node.feat < len(FEAT_NAMES) else f"f{node.feat}"
    print(f"{pad}IF {fn} <= {node.thr:.4f} (n={node.n})")
    show(node.left, depth + 1)
    print(f"{pad}else  # {fn} > {node.thr:.4f}")
    show(node.right, depth + 1)


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    n = len(a)
    return 1 - 6 * float(((ra - rb) ** 2).sum()) / (n * (n * n - 1))


def main():
    pool = sys.argv[1] if len(sys.argv) > 1 else "gnom/pool_4b_kld.json"
    metric = sys.argv[2] if len(sys.argv) > 2 else "damage_kld"
    X, y, models, gtags = load_pool(pool, metric=metric)
    models = np.asarray(models)
    uniq_m = sorted(set(models.tolist()))
    rng = np.random.default_rng(7)
    # random heldout (same spirit as trainer: group-disjoint)
    uniq_g = sorted(set(gtags))
    gperm = rng.permutation(len(uniq_g))
    gtr = set(gperm[:max(2, len(uniq_g) * 4 // 5)])
    gidx = np.array([uniq_g.index(t) for t in gtags])
    tr = np.array([i for i in range(len(X)) if gidx[i] in gtr])
    va = np.array([i for i in range(len(X)) if gidx[i] not in gtr])
    tree = grow(X[tr], y[tr])
    p = predict(tree, X)
    print(f"tree: heldout spearman={spearman(p[va], y[va]):.3f}")
    # LOMO
    acc = []
    for m in uniq_m:
        trm = np.where(models != m)[0]
        vam = np.where(models == m)[0]
        if len(vam) < 5 or len(trm) < 5:
            continue
        t2 = grow(X[trm], y[trm])
        acc.append(spearman(predict(t2, X)[vam], y[vam]))
    print(f"tree: LOMO={float(np.mean(acc)):.3f} "
          f"(per-model {[f'{s:.2f}' for s in acc]}) (bar 0.45)")
    print("--- rules ---")
    show(tree)


if __name__ == "__main__":
    main()
