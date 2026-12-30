#!/usr/bin/env python3
"""LOMO exam: Gnom v5.3.1 (allocator paths) vs v5.3.2 policy net.

For each exam model and budget, builds with three methods at matched
target sizes and scores wiki KLD vs the BF16 reference:
  v531     --utility gnom --netpred <v531 table> (production pins)
  v531fp   v531 + --legacy-modes --free-pins (embd demoted by old tags)
  v532     --policy <holdout artifact> (family held out of training)

Env: MERNIK_MODELS_DIR, MERNIK_REFS, WIKITEXT_DATA, MERNIK_LLAMA_CPP
(root of a llama.cpp checkout; builds use main.py discovery),
MERNIK_EXAM_WORK (default: policy-exam/), MERNIK_EMBD_WORK
(where the v531 pred_*.json tables live).
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
MODELS_DIR = os.environ.get("MERNIK_MODELS_DIR", "models")
REFS = os.environ.get("MERNIK_REFS", "refs")
EMBD_WORK = os.environ.get("MERNIK_EMBD_WORK", "models/embd-work")
WIKI = os.environ.get("WIKITEXT_DATA", "wiki.test.raw")
LLAMA_CPP = os.environ.get("MERNIK_LLAMA_CPP", "")

EXAM = {
    "rl17": {
        "model": "Spark-X2.5-1.7B-BF16.gguf",
        "imatrix": "Spark-X2.5-1.7B-imatrix.gguf",
        "netpred": os.path.join(EMBD_WORK, "pred_spark17_v531_rl17.json"),
        "features": "gnom/features/spark17_v54.npz",
        "policy": "gnom/artifacts/candidates/gnom_policy_v532_no_rl17.safetensors",
        "ref": os.path.join(REFS, "ref_spark17_bf16_wiki.dat"),
        "budgets": [1000, 1080, 1160],
    },
    "minicpm5_2b": {
        "model": "MiniCPM5-2B-BF16.gguf",
        "imatrix": "MiniCPM5-2B.imatrix.gguf",
        "netpred": os.path.join(EMBD_WORK, "pred_2b_v531_rl17.json"),
        "features": "gnom/features/minicpm5_2b_v54.npz",
        "policy": "gnom/artifacts/candidates/gnom_policy_v532_no_minicpm5_2b.safetensors",
        "ref": os.path.join(REFS, "ref_minicpm5_2b_bf16_wiki.dat"),
        "budgets": [1500, 1700, 1900],
    },
}


def llama_bin(name):
    if LLAMA_CPP:
        for cand in (os.path.join(LLAMA_CPP, "build/bin", name),
                     os.path.join(LLAMA_CPP, "build", name),
                     os.path.join(LLAMA_CPP, name)):
            if os.path.exists(cand):
                return cand
    return name  # PATH lookup


def run(cmd, logf):
    print("+", " ".join(cmd), flush=True)
    with open(logf, "a") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           text=True)
    return r.returncode


def build_args(method, cfg, budget, out_gguf):
    base = [PY, os.path.join(ROOT, "main.py"),
            "--model", os.path.join(MODELS_DIR, cfg["model"]),
            "--imatrix", os.path.join(MODELS_DIR, cfg["imatrix"]),
            "--size", str(budget), "--run", "--output", out_gguf]
    if LLAMA_CPP:
        base += ["--llama.cpp", LLAMA_CPP]
    if method == "v531":
        base += ["--utility", "gnom", "--netpred", cfg["netpred"]]
    elif method == "v531fp":
        base += ["--legacy-modes", "--free-pins",
                 "--utility", "gnom", "--netpred", cfg["netpred"]]
    elif method == "v532":
        base += ["--policy", os.path.join(ROOT, cfg["policy"]),
                 "--policy-features", os.path.join(ROOT, cfg["features"])]
    elif method == "v532q8":
        base += ["--policy", os.path.join(ROOT, cfg["policy"]),
                 "--policy-features", os.path.join(ROOT, cfg["features"]),
                 "--pin-small-tier", "Q8_0"]
    else:
        raise ValueError(method)
    return base


def score_kld(gguf, ref_dat, logf):
    cmd = [llama_bin("llama-perplexity"), "-m", gguf, "-f", WIKI,
           "-c", "1024", "-b", "2048", "-ub", "2048", "-s", "7",
           "-ngl", "99", "--load-mode", "mmap",
           "--kl-divergence", "--kl-divergence-base", ref_dat]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(logf, "a") as lf:
        lf.write(r.stdout or "")
        lf.write(r.stderr or "")
    txt = (r.stdout or "") + (r.stderr or "")
    def grab(pat):
        ms = re.findall(pat, txt)
        return float(ms[-1]) if ms else None
    out = {
        "kld_mean": grab(r"Mean\s+KLD:\s+(-?[\d.]+)"),
        "kld_median": grab(r"Median\s+KLD:\s+(-?[\d.]+)"),
        "kld_max": grab(r"Maximum\s+KLD:\s+(-?[\d.]+)"),
        "kld_p99": grab(r"99\.0%\s+KLD:\s+(-?[\d.]+)"),
    }
    if r.returncode != 0 or out["kld_mean"] is None:
        raise RuntimeError(f"KLD scoring failed rc={r.returncode} "
                           f"(see {logf}); first lines: "
                           f"{txt[:300]!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get(
        "MERNIK_EXAM_WORK", "policy-exam"))
    ap.add_argument("--models", default="rl17,minicpm5_2b")
    ap.add_argument("--methods", default="v531,v532,v531fp")
    ap.add_argument("--keep-builds", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    res_path = os.path.join(args.work, "exam_results.jsonl")
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            d = json.loads(line)
            if d.get("kld_mean"):
                done.add((d["model"], d["budget"], d["method"]))
    resf = open(res_path, "a")
    for mkey in [s for s in args.models.split(",") if s]:
        cfg = EXAM[mkey]
        for budget in cfg["budgets"]:
            for method in [s for s in args.methods.split(",") if s]:
                if (mkey, budget, method) in done:
                    print(f"skip done {mkey} {budget} {method}", flush=True)
                    continue
                tag = f"{mkey}_{budget}_{method}"
                gguf = os.path.join(args.work, tag + ".gguf")
                logf = os.path.join(args.work, tag + ".log")
                open(logf, "w").close()  # fresh log per attempt
                if os.path.exists(gguf):
                    os.remove(gguf)  # never score a stale build
                rc = run(build_args(method, cfg, budget, gguf), logf)
                if rc != 0 or not os.path.exists(gguf):
                    print(f"BUILD FAIL {tag} rc={rc}", flush=True)
                    continue
                mib = os.path.getsize(gguf) / 1048576
                if abs(mib - budget) > max(25.0, 0.02 * budget):
                    print(f"WARN size mismatch {tag}: actual {mib:.1f} "
                          f"MiB vs target {budget} (allocator saturation?)",
                          flush=True)
                sc = score_kld(gguf, cfg["ref"], logf)
                row = {"model": mkey, "budget": budget, "method": method,
                       "actual_mib": round(mib, 1), **sc}
                resf.write(json.dumps(row) + "\n"); resf.flush()
                print(f"RESULT {row}", flush=True)
                if not args.keep_builds:
                    os.remove(gguf)
    resf.close()
    print("=== EXAM DONE ===", flush=True)


if __name__ == "__main__":
    main()
