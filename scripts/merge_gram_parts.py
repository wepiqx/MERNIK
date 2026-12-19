#!/usr/bin/env python3
"""Merge append-part Gram files (<key>.gram.f32.part<N>) into cumulative
<key>.gram.f32 by fp64 summation. Use after capture with
LLAMA_IMATRIX_GRAM_APPEND_PARTS=1. Deletes parts after successful merge
unless --keep-parts."""
import argparse
import os
import re
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gram_dir")
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()
    d = args.gram_dir
    groups = {}
    for fn in sorted(os.listdir(d)):
        m = re.match(r"(.+\.gram\.f32)\.part(\d+)$", fn)
        if m:
            groups.setdefault(m.group(1), []).append(fn)
    print(f"keys with parts: {len(groups)}")
    merged = 0
    for base, parts in sorted(groups.items()):
        acc = None
        for fn in parts:
            arr = np.fromfile(os.path.join(d, fn), dtype=np.float32)
            if acc is None:
                acc = arr.astype(np.float64)
            else:
                assert acc.shape == arr.shape, fn
                acc += arr
        base_path = os.path.join(d, base)
        if os.path.exists(base_path):
            print(f"WARNING {base}: cumulative file exists alongside parts; parts-only sum written")
        out = acc.astype(np.float32)
        out.tofile(base_path)
        merged += 1
        if not args.keep_parts:
            for fn in parts:
                os.remove(os.path.join(d, fn))
    # verify manifest coverage
    man_path = os.path.join(d, "manifest.txt")
    missing = []
    if os.path.exists(man_path):
        for line in open(man_path):
            p = line.split()
            if len(p) == 3 and not os.path.exists(os.path.join(d, p[0] + ".gram.f32")):
                missing.append(p[0])
    print(f"merged {merged} keys; manifest missing after merge: {len(missing)}")
    for m in missing[:10]:
        print("  MISSING", m)


if __name__ == "__main__":
    main()
