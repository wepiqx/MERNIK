#!/usr/bin/env python3
"""Sequential (blockwise) dense GPTQ driven by llama.cpp-native Gram capture.

For each layer chunk: quantize current hybrid BF16 -> Q8_0, capture Grams
on the hybrid trajectory with the patched llama-imatrix, GPTQ-compensate
the chunk's Q4_K/Q6_K tensors (packed into the output GGUF, surgical
in-place on a copy of the baseline template), write dequantized values
back into the hybrid BF16. Weights for GPTQ always come from the ORIGINAL
source BF16, and packing/hybrid writes are idempotent, so a chunk can be
safely re-run. Architecture-agnostic: targets/grams discovered from GGUF
tensor types and capture manifests.
"""
import argparse
import gc
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf import GGUFReader
from gguf.quants import dequantize, GGMLQuantizationType as GQ, Q4_K, Q6_K
from gptq_core import weighted_rel_err
from gptq_q4k_spike import gptq_q4k, pack_q4k, params_to_arrays, slice_weights
from gptq_q6k import gptq_q6k, pack_q6k, params_to_arrays_q6k

HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, env_extra=None, timeout=3600, logfile=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    log("RUN " + " ".join(cmd[:6]) + " ...")
    if logfile:
        with open(logfile, "ab") as lf:
            r = subprocess.run(cmd, env=env, timeout=timeout, stdout=lf, stderr=lf)
    else:
        r = subprocess.run(cmd, env=env, timeout=timeout,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        tail = ""
        if logfile and os.path.exists(logfile):
            tail = open(logfile, "rb").read()[-600:].decode("utf-8", "replace")
        raise RuntimeError(f"command failed rc={r.returncode}: {' '.join(cmd[:4])} ...\n{tail}")
    return r


def load_manifests(gram_dir):
    dense, experts = {}, {}
    mpath = os.path.join(gram_dir, "manifest.txt")
    if not os.path.exists(mpath):
        return dense, experts
    for line in open(mpath):
        p = line.split()
        if len(p) != 3:
            continue
        key, d_in, tok = p[0], int(p[1]), int(p[2])
        path = os.path.join(gram_dir, key + ".gram.f32")
        m = re.match(r"^(.*)\.exp(\d+)$", key)
        if m:
            experts.setdefault(m.group(1), {})[int(m.group(2))] = (d_in, tok, path)
        else:
            dense[key] = (d_in, tok, path)
    return dense, experts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="quantized template GGUF (stock Q4_K_M)")
    ap.add_argument("--source", required=True, help="original BF16 GGUF")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--damp", type=float, default=0.1)
    ap.add_argument("--shrink-alpha", type=float, default=256.0)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = all")
    ap.add_argument("--imatrix-bin", default="/home/wepiqx/llama.cpp/build/bin/llama-imatrix")
    ap.add_argument("--quantize-bin", default="/home/wepiqx/llama.cpp/build/bin/llama-quantize")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-base-log", action="store_true",
                    help="skip baseline payload dequantization/Hessian logging (faster)")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.work_dir, exist_ok=True)
    hybrid = os.path.join(args.work_dir, "hybrid-bf16.gguf")
    hybrid_q8 = os.path.join(args.work_dir, "hybrid-q8.gguf")
    if not os.path.exists(hybrid):
        log(f"init hybrid from source (copy {os.path.getsize(args.source)} bytes)")
        shutil.copyfile(args.source, hybrid)
    if not os.path.exists(args.out):
        shutil.copyfile(args.baseline, args.out)

    rb = GGUFReader(args.baseline)
    Tb = {t.name: t for t in rb.tensors}
    rs = GGUFReader(args.source)
    Ts = {t.name: t for t in rs.tensors}
    layers = sorted({int(m.group(1)) for t in rb.tensors
                     for m in [re.match(r"blk\.(\d+)\.", t.name)] if m})
    chunks = [layers[i:i + args.chunk_size] for i in range(0, len(layers), args.chunk_size)]
    log(f"layers={layers[0]}..{layers[-1]} chunks={len(chunks)} size={args.chunk_size}")
    if args.max_chunks:
        chunks = chunks[:args.max_chunks]

    import ml_dtypes
    fout = open(args.out, "r+b")
    fhyb = open(hybrid, "r+b")
    t_all = time.time()

    for ci, chunk_layers in enumerate(chunks):
        log(f"=== CHUNK {ci} layers {chunk_layers[0]}-{chunk_layers[-1]} ===")
        gdir = os.path.join(args.work_dir, f"grams-chunk{ci}")
        os.makedirs(gdir, exist_ok=True)
        done_marker = os.path.join(gdir, ".capture_done")
        if os.path.exists(done_marker):
            log("capture exists, skipping")
        else:
            # Fresh capture: drop stale partials from a crashed previous run
            # (part sequence numbers would otherwise collide on merge).
            for fn in os.listdir(gdir):
                if ".part" in fn or fn.endswith(".gram.f32") or fn == "manifest.txt":
                    os.remove(os.path.join(gdir, fn))
            # 1) hybrid -> Q8 for capture trajectory
            if os.path.exists(hybrid_q8):
                os.remove(hybrid_q8)
            run([args.quantize_bin, hybrid, hybrid_q8, "Q8_0"], timeout=1800,
                logfile=os.path.join(args.work_dir, f"quantize-chunk{ci}.log"))
            # 2) capture grams on hybrid Q8
            only = ",".join(f"blk.{l}." for l in chunk_layers)
            env = {
                "LLAMA_IMATRIX_GRAM_DIR": gdir,
                "LLAMA_IMATRIX_GRAM_ONLY": only,
                "LLAMA_IMATRIX_GRAM_FLUSH_MB": "2048",
                "LLAMA_IMATRIX_GRAM_APPEND_PARTS": "1",
            }
            run([args.imatrix_bin, "-m", hybrid_q8, "-f", args.corpus,
                 "-o", os.path.join(args.work_dir, f"imatrix-chunk{ci}.gguf"),
                 "-c", "3072", "-np", "3", "-t", "8", "-ngl", "99", "--n-cpu-moe", "20"],
                env_extra=env, timeout=7200,
                logfile=os.path.join(args.work_dir, f"capture-chunk{ci}.log"))
            # 3) merge parts
            r = subprocess.run([sys.executable, os.path.join(HERE, "merge_gram_parts.py"), gdir],
                               capture_output=True, text=True)
            log("merge: " + (r.stdout.strip().splitlines() or [""])[-1])
            if r.returncode != 0:
                raise RuntimeError("merge failed: " + r.stderr[-500:])
            open(done_marker, "w").close()

        dense_g, expert_g = load_manifests(gdir)
        prefix = tuple(f"blk.{l}." for l in chunk_layers)
        targets = []
        for t in rb.tensors:
            tt = int(t.tensor_type)
            if tt not in (int(GQ.Q4_K), int(GQ.Q6_K)):
                continue
            if not t.name.startswith(prefix):
                continue
            if t.name in dense_g or t.name in expert_g:
                targets.append(t)
        log(f"chunk targets: {len(targets)}")

        for tb in targets:
            name = tb.name
            tt = int(tb.tensor_type)
            is_q6 = tt == int(GQ.Q6_K)
            ts = Ts[name]
            _shape = [int(d) for d in ts.shape]
            if len(_shape) == 3:
                cols, rows, n_expert = _shape
                slice_idx = list(range(n_expert))
                is_exp = True
            else:
                cols, rows = _shape
                n_expert = 1
                slice_idx = [None]
                is_exp = False
            block_bytes = 210 if is_q6 else 144
            slice_bytes = rows * (cols // 256) * block_bytes
            assert slice_bytes * n_expert == int(tb.n_bytes), name
            bf16_slice = rows * cols * 2
            assert bf16_slice * n_expert == int(ts.n_bytes), name

            pool_mean = None
            HA = {}
            if is_exp and args.shrink_alpha > 0 and name in expert_g:
                pool_sum, pool_tok = None, 0
                for ex0, (_d0, tok0, path0) in expert_g[name].items():
                    H0 = np.fromfile(path0, dtype=np.float32).reshape(cols, cols)
                    HA[ex0] = H0
                    pool_sum = H0.copy() if pool_sum is None else pool_sum + H0
                    pool_tok += tok0
                if pool_sum is not None and pool_tok > 0:
                    pool_mean = pool_sum / pool_tok
                del pool_sum

            errs_new, errs_base, skipped = [], [], 0
            for ex in slice_idx:
                if ex is None:
                    if name not in dense_g:
                        skipped += 1
                        continue
                    d_in, _tok, path = dense_g[name]
                    H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
                else:
                    if ex not in expert_g.get(name, {}):
                        skipped += 1
                        continue
                    d_in, _tok, path = expert_g[name][ex]
                    assert d_in == cols
                    if pool_mean is not None:
                        H = (HA[ex] + args.shrink_alpha * pool_mean).astype(np.float32)
                    else:
                        H = np.fromfile(path, dtype=np.float32).reshape(d_in, d_in)
                Wt = torch.tensor(slice_weights(ts, ex, rows, cols), device=dev)
                Ht = torch.tensor(H, device=dev)
                if is_q6:
                    Qn, codes, params = gptq_q6k(Wt, Ht, args.damp)
                    sc, d = params_to_arrays_q6k(params)
                    packed = pack_q6k(codes.cpu().numpy(), sc, d)
                else:
                    Qn, codes, params = gptq_q4k(Wt, Ht, args.damp)
                    ls, lm, d, dmin = params_to_arrays(params, rows)
                    packed = pack_q4k(codes.cpu().numpy(), ls, lm, d, dmin)
                assert len(packed) == slice_bytes, (name, len(packed), slice_bytes)
                # write packed codes into output GGUF
                fout.seek(int(tb.data_offset) + (ex or 0) * slice_bytes)
                fout.write(packed)
                # write dequantized BF16 values into hybrid
                bf16 = np.ascontiguousarray(Qn.cpu().numpy()).astype(ml_dtypes.bfloat16)
                assert bf16.nbytes == bf16_slice
                fhyb.seek(int(ts.data_offset) + (ex or 0) * bf16_slice)
                fhyb.write(bf16.tobytes())
                errs_new.append(weighted_rel_err(Wt, Qn, Ht))
                if not args.no_base_log:
                    Qb = torch.tensor(slice_weights(tb, ex, rows, cols), device=dev)
                    errs_base.append(weighted_rel_err(Wt, Qb, Ht))
                    del Qb
                del Wt, Ht, Qn
                torch.cuda.empty_cache()
            fout.flush()
            fhyb.flush()
            _hb = f"{np.mean(errs_base):.6f}" if errs_base else "skip"
            log(f"  {name} ({'Q6_K' if is_q6 else 'Q4_K'}): slices={len(errs_new)} skipped={skipped} "
                f"hess_new={np.mean(errs_new):.6f} hess_base={_hb}")
            del HA
            if pool_mean is not None:
                del pool_mean
            gc.collect()
        # verify hybrid still parses
        rh = GGUFReader(hybrid)
        assert len(rh.tensors) == len(Ts), "hybrid tensor count changed!"
        log(f"=== CHUNK {ci} DONE elapsed={time.time()-t_all:.0f}s ===")

    fout.close()
    fhyb.close()
    log(f"ALL CHUNKS DONE elapsed={time.time()-t_all:.0f}s out={args.out} "
        f"size={os.path.getsize(args.out)} baseline_size={os.path.getsize(args.baseline)}")
    assert os.path.getsize(args.out) == os.path.getsize(args.baseline)


if __name__ == "__main__":
    main()
