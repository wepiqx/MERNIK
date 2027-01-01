#!/usr/bin/env python3
"""Teacher allocation maps for the Gnom v5.3.2 policy net.

For each pool family, run the production allocator (bottom-up Gnom
greedy) fed with MEASURED damages (merged Q4 legs, embd legs included)
over a budget grid from the allocator floor to its ceiling. The
resulting unit->tier maps are the supervision for the policy net:
the net learns "features + budget -> tier" directly, generalizing
the measured-damage allocator to unseen models.

Unlabeled units (router/MTP/small tensors never swept) get a sentinel
damage (10x max measured) so the teacher keeps them at their class
ceiling — the policy then learns the pin law from features instead
of having it break the map.

    MERNIK_DATA_ROOT=/data MERNIK_MODELS_DIR=/models \
        python scripts/policy_teacher_maps.py --out teacher_maps.jsonl

Families whose model/imatrix/label files are missing are skipped.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import optimal_classify
from policy_common import allocator_groups, size_of

# family -> (model gguf, imatrix gguf, [label files in data-root assets/labels])
FAMILIES = {
    "rl17": ("Spark-X2.5-1.7B-BF16.gguf", "Spark-X2.5-1.7B-imatrix.gguf",
             ["damage_17b_rlmini_kldonly.jsonl", "damage_17b_embd_q4.jsonl"]),
    "rl4b": ("Spark-X2.5-4B.gguf", "Spark-X2.5-4B-imatrix.gguf",
             ["damage_4b_rlmini_kldonly.jsonl", "damage_4b_embd_q4.jsonl"]),
    "minicpm5_2b": ("MiniCPM5-2B-BF16.gguf", "MiniCPM5-2B.imatrix.gguf",
                    ["damage_minicpm5_2b_rlmini_kldonly.jsonl"]),
    "ling_moe": ("Ling-3.0-tiny-bf16.gguf", None,
                 ["ling_moe_q4_rankonly_2026-10-29.jsonl"]),
    "lfm3": ("LFM3-1.7B-BF16.gguf", "LFM3-rl-raw.imatrix",
             ["damage_lfm3_q4_rankonly_2026-10-30.jsonl"]),
    # rl9b = Qwen3.5-9B / Ornith-1.5-9B heretic family (same qwen35 geometry;
    # labels measured on Ornith, BF16 geometry from the Qwen3.5 base).
    "rl9b": ("Qwen3.5-9B-base-BF16.gguf", "Qwen3.5-9B-v03-imatrix.gguf",
             ["ornith_q4_rankonly_2026-10-30.jsonl"]),
}
LING_IMATRIX_ENV = "MERNIK_LING_IMATRIX"
BUDGET_FRACS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.88, 1.0]


def load_measured(label_paths):
    dmg = {}
    for path in label_paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("unit") == "BASELINE" or d.get("damage_kld") is None:
                    continue
                u = d["unit"]
                if u in dmg and abs(dmg[u] - d["damage_kld"]) > 1e-12:
                    print(f"  WARN duplicate unit {u}: {dmg[u]} vs "
                          f"{d['damage_kld']} (keeping first)", flush=True)
                    continue
                dmg[u] = float(d["damage_kld"])
    return dmg


def classify(imp, tied, model, target, netpred_path):
    a, _padded = optimal_classify(
        imp, tied, model, target_size_mib=target, allow_q3=False,
        free_pins=True,
        uopt={"mode": "gnom", "top_down": False, "netpred": netpred_path},
        pin_small=0, legacy_1d=False)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="policy-teacher/teacher_maps.jsonl")
    ap.add_argument("--families", default="",
                    help="comma-separated subset (default: all available)")
    args = ap.parse_args()

    models_dir = os.environ.get("MERNIK_MODELS_DIR", "models")
    data_root = os.environ.get("MERNIK_DATA_ROOT", "")
    lab_dir = os.path.join(data_root, "assets/labels") if data_root else ""
    want = {s for s in args.families.split(",") if s}

    rows = []
    for fam, (mfile, ifile, labelfiles) in FAMILIES.items():
        if want and fam not in want:
            continue
        mpath = os.path.join(models_dir, mfile)
        if fam == "ling_moe":
            ipath = os.environ.get(LING_IMATRIX_ENV, "")
        else:
            ipath = os.path.join(models_dir, ifile or "")
        lpaths = [os.path.join(lab_dir, f) for f in labelfiles]
        missing = [p for p in [mpath, ipath] + lpaths if not os.path.exists(p)]
        if missing:
            print(f"SKIP {fam}: missing {missing}", flush=True)
            continue

        groups, model, imp, tied, prep = allocator_groups(mpath, ipath)
        measured = load_measured(lpaths)
        sentinel = max(measured.values()) * 10 if measured else 1.0
        netpred = {g["tag"]: measured.get(g["tag"], sentinel) for g in groups}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np_path = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                               f"netpred_measured_{fam}.json")
        with open(np_path, "w") as f:
            json.dump(netpred, f, indent=1)
        covered = sum(1 for g in groups if g["tag"] in measured)
        print(f"{fam}: {len(groups)} groups, measured {covered}, "
              f"sentinel {sentinel:.4f}", flush=True)

        a_floor = classify(imp, tied, model, 1.0, np_path)
        s_floor = size_of(a_floor, prep)
        a_ceil = classify(imp, tied, model, 1e7, np_path)
        s_ceil = size_of(a_ceil, prep)
        print(f"  floor {s_floor:.1f} MiB  ceiling {s_ceil:.1f} MiB", flush=True)

        for frac in BUDGET_FRACS:
            target = s_floor + frac * (s_ceil - s_floor)
            a = a_floor if frac == 0 else a_ceil if frac == 1 else \
                classify(imp, tied, model, max(target, 1.0), np_path)
            est = size_of(a, prep)
            span = (est - s_floor) / max(s_ceil - s_floor, 1e-9)
            for g in groups:
                from collections import Counter
                cnt = Counter(a.get(n) for n in g["tensors"])
                tier = cnt.most_common(1)[0][0] if cnt else None
                if len(cnt) > 1:
                    print(f"  WARN mixed tiers in {g['tag']}: {dict(cnt)} "
                          f"(label= majority)", flush=True)
                rows.append({
                    "family": fam, "unit": g["tag"], "tensors": g["tensors"],
                    "tier": tier, "mixed": len(cnt) > 1,
                    "budget_mib": round(est, 2),
                    "budget_ratio": round(est / s_ceil, 6) if s_ceil else 0,
                    "span_frac": round(span, 6),
                    "damage_kld": measured.get(g["tag"]),
                    "padded_ne": g["padded_ne"],
                })
            print(f"  frac={frac:.2f} target={target:.0f} est={est:.1f} MiB",
                  flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} teacher rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
