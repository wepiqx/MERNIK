#!/usr/bin/env python3
"""SOOM (STAY ON ONE MODEL): cross-model distribution drift exam.

Adding training data for family X (new heads/legs) can shift the
allocation distribution on OTHER models Y (shared tensors/features
move together). SOOM measures that: given artifact A (trained
without X) and artifact B (trained with X), compare allocation maps
on every other model Y at matched budgets — MiB-weighted tier churn,
embd/output tier flips, and measurable regret change on Y (via the
LOMO v1 measured curves). Drift with regret change ~0 is a harmless
reshuffle; drift with regret worsening is interference to watch
before shipping a retrain.

    MERNIK_DATA_ROOT=/data MERNIK_MODELS_DIR=/models \
    python scripts/soom.py \
        --base gnom/artifacts/candidates/gnom_policy_v532_no_rl17.safetensors \
        --new  gnom/artifacts/candidates/gnom_policy_v532_exam.safetensors \
        --added rl17 --models rl17,minicpm5_2b,ling_moe,lfm3
"""
import argparse
import importlib.util
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))), "gnom"))

from policy_common import (allocator_groups, curve_damage,  # noqa: E402
                           load_measured_points, tier_bpw)
from train_gnom import resolve_pool_path  # noqa: E402

EMBD_TAGS = {"token_embd", "output", "token_embd+output"}
LADDER = None  # built in main from constants.TIER_ORDER + F16


def tier_of_spec(model_name):
    if "_iq3" in model_name:
        return "IQ3_S"
    if model_name.endswith("_q3"):
        return "Q3_K"
    return "Q4_K"


def load_lomo_helpers():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "lomo_v1.py")
    spec = importlib.util.spec_from_file_location("lomo_v1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="artifact WITHOUT the added family")
    ap.add_argument("--new", required=True, help="artifact WITH the added family")
    ap.add_argument("--added", default="", help="family added in --new (label)")
    ap.add_argument("--models", default="rl17,minicpm5_2b,rl4b,ling_moe,lfm3")
    ap.add_argument("--pool", default="gnom/pool_fracture_v532.json")
    ap.add_argument("--fracs", default="0.25,0.5,0.75,0.95")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from constants import TIER_ORDER
    ladder = list(TIER_ORDER) + (["F16"] if "F16" not in TIER_ORDER else [])
    lidx = {t: i for i, t in enumerate(ladder)}
    lomo = load_lomo_helpers()
    spec_t = importlib.util.spec_from_file_location(
        "policy_teacher_maps",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "policy_teacher_maps.py"))
    teacher_mod = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(teacher_mod)
    FAMILIES = teacher_mod.FAMILIES

    from policy_predict import predict_map, project
    from classifier import K_QUANTS, _size_mib

    models_dir = os.environ.get("MERNIK_MODELS_DIR", "models")
    by_fam = lomo.family_specs(args.pool)
    results = []
    for fam in [s for s in args.models.split(",") if s]:
        if fam not in FAMILIES or fam not in by_fam:
            print(f"SKIP {fam}: no spec")
            continue
        mfile, ifile, _l = FAMILIES[fam]
        ipath = os.environ.get("MERNIK_LING_IMATRIX", "") \
            if fam == "ling_moe" else os.path.join(models_dir, ifile or "")
        mpath = os.path.join(models_dir, mfile)
        files_by_tier, feat = {}, None
        for sp in by_fam[fam]:
            files_by_tier.setdefault(
                tier_of_spec(sp["model"]), []).append(
                str(resolve_pool_path(sp["labels"])))
            feat = str(resolve_pool_path(sp["features"]))
        all_lab = [p for ps in files_by_tier.values() for p in ps]
        if any(not os.path.exists(p) for p in [mpath, ipath] + all_lab):
            print(f"SKIP {fam}: missing model/imatrix/labels")
            continue
        points = load_measured_points(files_by_tier)
        groups, model, imp, tied, prep = allocator_groups(mpath, ipath)
        measured_d4 = {u for u, p in points.items() if "Q4_K" in p}
        # budget span from the oracle allocator (same protocol as LOMO)
        np_meas = os.path.join(
            os.environ.get("MERNIK_EXAM_WORK", "policy-exam"),
            f"lomo_netpred_{fam}.json")
        if not os.path.exists(np_meas):
            sentinel = 1.0
            with open(np_meas, "w") as f:
                json.dump({g["tag"]: points.get(g["tag"], {}).get(
                    "Q4_K", sentinel) for g in groups}, f)
        from policy_common import size_of
        s_floor = size_of(lomo.classify(imp, tied, model, 1.0, np_meas,
                                        allowed=lomo.CORE_TIERS), prep)
        s_q5 = size_of(lomo.classify(imp, tied, model, 1e7, np_meas,
                                     allowed=lomo.CORE_TIERS), prep)
        print(f"\n== {fam} (added={args.added or '?'}) "
              f"floor {s_floor:.0f} all-Q5 {s_q5:.0f} MiB", flush=True)

        bundle = (groups, model, imp, tied, prep)

        def tiers_at(art, tgt):
            _g, tiers, dmgs, _p, _m, _i, _t = predict_map(
                art, feat, mpath, ipath, tgt, bundle=bundle)
            aa, _pp = project(_g, tiers, dmgs, _p, _i, _m, tgt,
                              pin_small=0.0, tier_cap="Q5_K")
            return lomo.group_tiers(aa, groups)

        def gbytes(g, tier):
            tot = 0.0
            for n in g["tensors"]:
                pne = prep["padded_ne_map"].get(
                    n, prep["ne_map"].get(n, 0))
                tot += _size_mib(tier, pne if tier in K_QUANTS
                                 else prep["ne_map"].get(n, 0),
                                 prep["f32_map"].get(n, False))
            return tot

        for frac in [float(x) for x in args.fracs.split(",") if x]:
            tgt = s_floor + frac * (s_q5 - s_floor)
            ta = tiers_at(args.base, tgt)
            tb = tiers_at(args.new, tgt)
            churn_bytes = tot_bytes = 0.0
            w_delta = 0.0
            for g in groups:
                ba = gbytes(g, ta[g["tag"]]) if ta.get(g["tag"]) else 0.0
                tot_bytes += ba
                if ta.get(g["tag"]) != tb.get(g["tag"]):
                    churn_bytes += ba
                    if ta.get(g["tag"]) in lidx and tb.get(g["tag"]) in lidx:
                        w_delta += ba * abs(lidx[tb[g["tag"]]]
                                            - lidx[ta[g["tag"]]])
            churn = churn_bytes / tot_bytes if tot_bytes else float("nan")
            wdelta = w_delta / tot_bytes if tot_bytes else float("nan")
            labeled = [t for t in measured_d4]
            da = sum(curve_damage(points[t], ta[t]) for t in labeled)
            db = sum(curve_damage(points[t], tb[t]) for t in labeled)
            emb = {t: (ta.get(t), tb.get(t)) for t in EMBD_TAGS
                   if t in measured_d4}
            row = {"family": fam, "added": args.added,
                   "budget_mib": round(tgt, 1), "frac": frac,
                   "churn_mib_frac": round(churn, 4),
                   "wmean_tier_delta": round(wdelta, 3),
                   "regret_abs_base": round(da, 5),
                   "regret_abs_new": round(db, 5),
                   "embd_base_to_new": emb}
            print(f"  frac={frac:.2f} {tgt:7.0f} MiB churn={churn:.3f} "
                  f"wTierDelta={wdelta:.3f} dmg {da:.5f}->{db:.5f} "
                  f"embd={emb}", flush=True)
            results.append(row)

    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
