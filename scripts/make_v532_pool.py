#!/usr/bin/env python3
"""Build the v5.3.2 training pool (gnom/pool_fracture_v532.json).

Starts from the v5.3 pool specs, swaps in v54 features (36 cols: v53 +
is_token_embd/is_output; padded copies for families without embd legs),
and appends the embd legs + the MiniCPM5-2B leg. Every spec carries an
explicit "family" (the spec "model" keeps its historical name).

    MERNIK_DATA_ROOT=/path/to/data-root python scripts/make_v532_pool.py

Spark4B embd specs are included only when their label files exist
under ${MERNIK_DATA_ROOT}/assets/labels — rerun after the probe lands.
Re-running is deterministic (sorted, stable output).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("MERNIK_DATA_ROOT", "")
LAB = os.path.join(DATA, "assets/labels") if DATA else ""

FEAT54 = {
    "rl17": "gnom/features/spark17_v54.npz",
    "rl4b": "gnom/features/spark4b_v54.npz",
    "rl9b": "gnom/features/ornith_v54p.npz",
    "ling_moe": "gnom/features/ling_v54p.npz",
    "lfm3": "gnom/features/lfm3_v54p.npz",
}


def fam_of(model):
    return model.rsplit("_", 1)[0]


def main():
    src = os.path.join(ROOT, "gnom/pool_fracture_lfm3_2026-11-04_v53.json")
    specs = json.load(open(src))
    out = []
    for sp in specs:
        fam = fam_of(sp["model"])
        sp = dict(sp)
        sp["features"] = FEAT54[fam]
        sp["family"] = fam
        out.append(sp)

    def embd(fam, tier_tag, fname):
        path = os.path.join(LAB, fname)
        if not DATA or not os.path.exists(path):
            print(f"  SKIP {fname}: not in data root (rerun after probe)")
            return
        drop_bpw = {"q4": 4.5, "iq3": 3.44}[tier_tag]  # TIER_BPW Q4_K / IQ3_S
        out.append({
            "features": FEAT54[fam],
            "labels": "${MERNIK_DATA_ROOT}/assets/labels/" + fname,
            "model": f"{fam}_embd_{tier_tag}",
            "family": fam,
            "base_bpw": 5.5,
            "drop_bpw": drop_bpw,
            "metric": "damage_kld",
        })
        print(f"  + {fam} embd {tier_tag} ({fname})")

    embd("rl17", "q4", "damage_17b_embd_q4.jsonl")
    embd("rl17", "iq3", "damage_17b_embd_iq3s.jsonl")
    embd("rl4b", "q4", "damage_4b_embd_q4.jsonl")
    embd("rl4b", "iq3", "damage_4b_embd_iq3s.jsonl")

    p2b = os.path.join(LAB, "damage_minicpm5_2b_rlmini_kldonly.jsonl")
    if DATA and os.path.exists(p2b):
        out.append({
            "features": "gnom/features/minicpm5_2b_v54.npz",
            "labels": "${MERNIK_DATA_ROOT}/assets/labels/damage_minicpm5_2b_rlmini_kldonly.jsonl",
            "model": "minicpm5_2b_q4",
            "family": "minicpm5_2b",
            "base_bpw": 5.5,
            "drop_bpw": 4.5,
            "metric": "damage_kld",
        })
        print("  + minicpm5_2b q4 leg")
    else:
        print("  SKIP minicpm5_2b leg: file missing")

    dst = os.path.join(ROOT, "gnom/pool_fracture_v532.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {dst}: {len(out)} specs "
          f"(families: {sorted({s['family'] for s in out})})")


if __name__ == "__main__":
    main()
