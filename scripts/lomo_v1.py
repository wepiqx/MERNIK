#!/usr/bin/env python3
"""LOMO v1: leave-one-MODEL-out allocation exam (strict, cheap).

Protocol: for a held-out family, every leg/tier of that family is
excluded from candidate training (policy artifacts must be trained
with --holdout-family <fam>; leakage is detected from artifact
metadata and flagged). Candidates are scored IN-PROCESS (no GGUF
builds) against measured damage curves:

  - regret ratio vs the measured-damage oracle allocator at matched
    budgets. Core grid caps tiers at Q5_K (measured region only,
    budgets Q4-floor..all-Q5); appendix grid goes sub-Q4 with the
    full ladder <=Q5_K and extrapolated curves (non-gating).
  - damage Spearman vs measured (canonical bar 0.45, timp baseline),
  - embd/output slice as a separate gate (never averaged away).

Curve model: measured points (Q5_K=0, Q4_K, Q3_K, IQ3_S-embd),
log-linear in bpw between points, log-linear extrapolation below
the lowest point (see policy_common.curve_damage). Units without a
measured Q4 leg are excluded from regret sums (coverage printed).

    MERNIK_DATA_ROOT=/data MERNIK_MODELS_DIR=/models \
    python scripts/lomo_v1.py \
        --policy-map rl17=gnom/artifacts/..._no_rl17.safetensors,\
minicpm5_2b=gnom/artifacts/..._no_minicpm5_2b.safetensors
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

from classifier import optimal_classify  # noqa: E402
from constants import TIER_ORDER  # noqa: E402
from policy_common import (allocator_groups, curve_damage,  # noqa: E402
                           load_measured_points, size_of, tier_bpw)
from train_gnom import resolve_pool_path  # noqa: E402

BAR_SPEARMAN = 0.45
BAR_REGRET_MID = 1.25
EMBD_TAGS = {"token_embd", "output", "token_embd+output"}
CORE_TIERS = ["Q4_K", "Q5_K"]
APP_TIERS = [t for t in TIER_ORDER
             if tier_bpw(t) is not None and tier_bpw(t) <= 5.5]


def tier_of_spec(model_name):
    if "_iq3" in model_name:
        return "IQ3_S"
    if model_name.endswith("_q3"):
        return "Q3_K"
    return "Q4_K"


def family_specs(pool_path):
    specs = json.load(open(pool_path))
    by_fam = {}
    for sp in specs:
        fam = sp.get("family") or sp["model"].rsplit("_", 1)[0]
        by_fam.setdefault(fam, []).append(sp)
    return by_fam


def classify(imp, tied, model, target, netpred_path, allowed=None):
    a, _p = optimal_classify(
        imp, tied, model, target_size_mib=max(target, 1.0),
        allow_q3=False, free_pins=True,
        uopt={"mode": "gnom", "top_down": False, "netpred": netpred_path},
        pin_small=0, legacy_1d=False, allowed_tiers=allowed)
    return a


def group_tiers(assignments, groups):
    out = {}
    for g in groups:
        cnt = Counter(assignments.get(n) for n in g["tensors"])
        out[g["tag"]] = cnt.most_common(1)[0][0] if cnt else None
    return out


def regret(points_by_unit, cand_tiers, oracle_tiers, tags):
    num = sum(curve_damage(points_by_unit[t], cand_tiers[t]) for t in tags)
    den = sum(curve_damage(points_by_unit[t], oracle_tiers[t]) for t in tags)
    return (num / den if den > 1e-12 else float("nan")), num, den


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="gnom/pool_fracture_v532.json")
    ap.add_argument("--policy-map", default="",
                    help="fam=artifact.safetensors,... (holdout-trained)")
    ap.add_argument("--families", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-appendix", action="store_true")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "policy_teacher_maps",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "policy_teacher_maps.py"))
    teacher_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher_mod)
    FAMILIES = teacher_mod.FAMILIES

    models_dir = os.environ.get("MERNIK_MODELS_DIR", "models")
    by_fam = family_specs(args.pool)
    pol_map = {}
    for part in args.policy_map.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            pol_map[k.strip()] = v.strip()
    want = {s for s in args.families.split(",") if s}

    results = []
    for fam in sorted(by_fam):
        if want and fam not in want:
            continue
        if fam not in FAMILIES:
            print(f"SKIP {fam}: no model spec in teacher FAMILIES")
            continue
        mfile, ifile, _labs = FAMILIES[fam]
        if fam == "ling_moe":
            ipath = os.environ.get("MERNIK_LING_IMATRIX", "")
        else:
            ipath = os.path.join(models_dir, ifile or "")
        mpath = os.path.join(models_dir, mfile)
        files_by_tier = {}
        feat = None
        for sp in by_fam[fam]:
            files_by_tier.setdefault(
                tier_of_spec(sp["model"]), []).append(
                str(resolve_pool_path(sp["labels"])))
            feat = str(resolve_pool_path(sp["features"]))
        all_lab = [p for ps in files_by_tier.values() for p in ps]
        missing = [p for p in [mpath, ipath] + all_lab
                   if not os.path.exists(p)]
        if missing:
            print(f"SKIP {fam}: missing {missing}")
            continue
        points = load_measured_points(files_by_tier)
        groups, model, imp, tied, prep = allocator_groups(mpath, ipath)
        gtags = [g["tag"] for g in groups]
        measured_d4 = {u: p["Q4_K"] for u, p in points.items()
                       if "Q4_K" in p}
        sentinel = max(measured_d4.values()) * 10 if measured_d4 else 1.0
        tmpdir = os.environ.get("MERNIK_EXAM_WORK", "policy-exam")
        os.makedirs(tmpdir, exist_ok=True)
        np_meas = os.path.join(tmpdir, f"lomo_netpred_{fam}.json")
        with open(np_meas, "w") as f:
            json.dump({t: measured_d4.get(t, sentinel) for t in gtags}, f)
        timp_dmg = {}
        for g in groups:
            vals = [imp[n]["importance_mean"] for n in g["tensors"]
                    if n in imp and "importance_mean" in imp[n]]
            timp_dmg[g["tag"]] = float(np.mean(vals)) if vals else 0.0
        np_timp = os.path.join(tmpdir, f"lomo_timp_{fam}.json")
        with open(np_timp, "w") as f:
            json.dump(timp_dmg, f)

        s_floor = size_of(classify(imp, tied, model, 1.0, np_meas,
                                   allowed=CORE_TIERS), prep)
        s_q5 = size_of(classify(imp, tied, model, 1e7, np_meas,
                                allowed=CORE_TIERS), prep)
        labeled = [t for t in gtags if t in measured_d4]
        embd_tags = [t for t in labeled if t in EMBD_TAGS]
        print(f"\n== {fam}: {len(groups)} groups, labeled {len(labeled)}, "
              f"embd labeled {embd_tags}, floor {s_floor:.0f} MiB "
              f"all-Q5 {s_q5:.0f} MiB", flush=True)
        y = [measured_d4[t] for t in labeled]
        sp_timp = spearman([timp_dmg[t] for t in labeled], y)
        print(f"  timp Spearman={sp_timp:.3f} (bar {BAR_SPEARMAN})",
              flush=True)

        art = pol_map.get(fam)
        pol_dmg = None
        if art:
            from safetensors import safe_open
            with safe_open(art, framework="pt") as fh:
                meta = json.loads(fh.metadata()["meta"])
            ho = meta.get("holdout_family")
            if ho != fam:
                print(f"  WARN LEAK: artifact holdout={ho!r} != {fam!r} "
                      f"(family was in training)", flush=True)

        def policy_at(tgt):
            from policy_predict import predict_map, project
            _g, tiers, dmgs, _p, _m, _i, _t = predict_map(
                art, feat, mpath, ipath, tgt)
            aa, _pp = project(_g, tiers, dmgs, _p, _i, _m, tgt,
                              pin_small=0.0, tier_cap="Q5_K")
            return group_tiers(aa, groups), dmgs

        if art:
            _ct, pol_dmg = policy_at((s_floor + s_q5) / 2)
            sp_pol = spearman([pol_dmg[t] for t in labeled], y) \
                if pol_dmg else float("nan")
            print(f"  policy dmg-head Spearman={sp_pol:.3f}", flush=True)
        else:
            sp_pol = float("nan")

        def evaluate(budgets, label, allowed):
            for tgt in budgets:
                oracle = group_tiers(
                    classify(imp, tied, model, tgt, np_meas,
                             allowed=allowed), groups)
                row = {"family": fam, "grid": label,
                       "budget_mib": round(tgt, 1)}
                _r, _num, den_o = regret(points, oracle, oracle, labeled)
                row["oracle_damage"] = round(den_o, 5)
                ct = group_tiers(
                    classify(imp, tied, model, tgt, np_timp,
                             allowed=allowed), groups)
                r, _n, _d = regret(points, ct, oracle, labeled)
                row["regret_timp"] = round(r, 4) if r == r else None
                if art:
                    pct, _dm = policy_at(tgt)
                    r, _n, _d = regret(points, pct, oracle, labeled)
                    row["regret_policy"] = round(r, 4) if r == r else None
                    if embd_tags:
                        re_, _n2, de = regret(points, pct, oracle,
                                               embd_tags)
                        row["regret_policy_embd"] = round(re_, 4) \
                            if re_ == re_ else None
                        row["embd_oracle_damage"] = round(de, 5)
                        row["embd_tiers_policy"] = {
                            t: pct.get(t) for t in embd_tags}
                        row["embd_tiers_oracle"] = {
                            t: oracle.get(t) for t in embd_tags}
                print(f"  [{label}] {tgt:7.0f} MiB oracle_dmg={den_o:.5f} "
                      f"regret timp={row.get('regret_timp')} "
                      f"policy={row.get('regret_policy')} "
                      f"policy_embd={row.get('regret_policy_embd')}",
                      flush=True)
                results.append(row)

        core = [s_floor + f * (s_q5 - s_floor)
                for f in (0.0, 0.25, 0.5, 0.75, 0.95)]
        evaluate(core, "core", CORE_TIERS)
        if not args.no_appendix:
            evaluate([s_floor * f for f in (0.8, 0.9)],
                     "appendix-subq4", APP_TIERS)
        results.append({"family": fam, "grid": "spearman",
                        "timp": round(sp_timp, 4),
                        "policy_dmg": round(sp_pol, 4) if sp_pol == sp_pol
                        else None, "n_labeled": len(labeled)})

    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
