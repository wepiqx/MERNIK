#!/usr/bin/env python3
"""GPTQ-compensate selected GGUF tensors in FP space, write BF16 copy.

Reads Gram matrices dumped by the patched llama-imatrix
(LLAMA_IMATRIX_GRAM_DIR, manifest.txt + <tensor>.gram.f32), runs the
GPTQ core (scripts/gptq_core.py) per tensor at the given pallet, and
streams out a BF16 GGUF identical to the source except compensated
tensors hold dequantized GPTQ values. Feed the output to MERNIK
main.py for allocation-identical requantization (double rounding is
the known prototype caveat; native K-quant packing is the follow-up).

Usage:
  python scripts/gptq_compensate.py --model M-BF16.gguf --gram-dir DIR \
      --out M-BF16-gptqcomp.gguf [--bits 4] [--group-size 128] [--damp 0.01]
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf
from gguf import GGUFReader
from gguf.quants import dequantize
from graft_mtp3 import pack_str, pack_field
from gptq_core import gptq_quantize, weighted_rel_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gram-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # manifest entries may live in nested group subdirs (gram-zayaq8-full/gNN/)
    manifest = {}   # key -> (d_in, tokens, path)
    for root, _dirs, files in os.walk(args.gram_dir):
        if "manifest.txt" not in files:
            continue
        with open(os.path.join(root, "manifest.txt")) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 3:
                    manifest[parts[0]] = (int(parts[1]), int(parts[2]),
                                          os.path.join(root, parts[0] + ".gram.f32"))
    import re as _re
    expert_groups = {}  # base tensor -> {expert_idx: (d_in, tokens, path)}
    dense_grams = {}
    for key, val in manifest.items():
        m = _re.match(r"^(.*)\.exp(\d+)$", key)
        if m:
            expert_groups.setdefault(m.group(1), {})[int(m.group(2))] = val
        else:
            dense_grams[key] = val
    print(f"gram tensors: dense={len(dense_grams)} expert_tensors={len(expert_groups)}")

    r = GGUFReader(args.model)
    T = {t.name: t for t in r.tensors}

    # Architecture-independent blacklist: tensors stored F32 in the source
    # stay exact F32 through llama-quantize, so compensating them injects
    # error for nothing (and writing them back as BF16 corrupts offsets).
    from gguf.constants import GGMLQuantizationType as GQ
    f32_blacklist = {n for n, t in T.items() if int(t.tensor_type) == int(GQ.F32)}
    print(f"F32 source tensors (blacklist, never compensated): {len(f32_blacklist)}")
    for n in sorted(f32_blacklist & set(dense_grams)):
        print(f"  blacklist dense gram: {n}")
        del dense_grams[n]
    for n in sorted(f32_blacklist & set(expert_groups)):
        print(f"  blacklist expert gram: {n}")
        del expert_groups[n]
    dev = args.device if torch.cuda.is_available() else "cpu"

    def gptq_slice(W2d, H):
        Wt = torch.tensor(W2d, device=dev)
        Ht = torch.tensor(H, device=dev)
        Q = gptq_quantize(Wt, Ht, args.bits, args.group_size,
                          args.block_size, args.damp)
        err = weighted_rel_err(Wt, Q, Ht)
        return Q.cpu().numpy().astype(np.float32), err

    def compensated(name):
        t = T[name]
        W = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
        if name in dense_grams:
            d_in, _tokens, path = dense_grams[name]
            if W.ndim != 2 or W.shape[-1] != d_in:
                raise ValueError(f"{name}: unexpected shape {W.shape}, d_in={d_in}")
            H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            Q, err = gptq_slice(W, H)
            print(f"  {name}: hessian_rel_err={err:.5f}", flush=True)
            return Q
        # expert tensor: W is (n_expert, out, in); compensate per-expert slices
        exps = expert_groups[name]
        if W.ndim != 3:
            raise ValueError(f"{name}: expected 3D expert tensor, got {W.shape}")
        out = W.copy()
        errs = []
        for ex_idx, (d_in, _tokens, path) in sorted(exps.items()):
            if ex_idx >= W.shape[0] or W.shape[-1] != d_in:
                continue
            H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
            Q, err = gptq_slice(W[ex_idx], H)
            out[ex_idx] = Q
            errs.append(err)
        print(f"  {name}: experts={len(errs)} mean_hessian_rel_err="
              f"{(sum(errs) / len(errs) if errs else float('nan')):.5f}", flush=True)
        return out

    # header: kv (excluding GGUF.*) + tensor infos, same construction as smooth_quant.py
    parts = []
    for k, f in r.fields.items():
        if k.startswith("GGUF."):
            continue
        b = pack_field(k, f)
        if b is not None:
            parts.append(b)
    kv_raw = b"".join(parts)
    ti_raw, off, order = b"", 0, []
    from gguf.constants import GGMLQuantizationType as GQ
    for t in r.tensors:
        name = t.name
        dims = [int(d) for d in t.shape]
        ti_raw += pack_str(name)
        ti_raw += struct.pack("<I", len(dims))
        for d in dims:
            ti_raw += struct.pack("<Q", d)
        ti_raw += struct.pack("<I", int(t.tensor_type))
        ti_raw += struct.pack("<Q", off)
        ne = 1
        for d in dims:
            ne *= d
        bpe = 4 if int(t.tensor_type) == int(GQ.F32) else 2
        off += ne * bpe
        off += (32 - off % 32) % 32
        order.append(name)
    hdr = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(order))
    hdr += struct.pack("<Q", len(parts)) + kv_raw + ti_raw
    hdr += b"\x00" * ((32 - len(hdr) % 32) % 32)

    import ml_dtypes
    written = 0
    with open(args.out, "wb") as fout:
        fout.write(hdr)
        for name in order:
            t = T[name]
            if name in dense_grams or name in expert_groups:
                arr = compensated(name)
                raw = np.ascontiguousarray(arr).astype(ml_dtypes.bfloat16).tobytes()
            else:
                raw = np.ascontiguousarray(t.data).tobytes()
            dims = [int(d) for d in t.shape]
            ne = 1
            for d in dims:
                ne *= d
            expected = ne * (4 if int(t.tensor_type) == int(GQ.F32) else 2)
            if len(raw) != expected:
                raise SystemExit(f"SHORT WRITE {name}: shape={t.shape} type={t.tensor_type} "
                                 f"expected={expected} actual={len(raw)}")
            fout.write(raw)
            pad = (32 - len(raw) % 32) % 32
            fout.write(b"\x00" * pad)
            written += len(raw) + pad
    print(f"payload written: {written} bytes")
    print("wrote", args.out, os.path.getsize(args.out))


if __name__ == "__main__":
    main()
