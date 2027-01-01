"""Policy-net inference for Gnom v5.3.2 (see scripts/train_policy_gnom.py).

predict_map() turns pooled unit features + a target size into a
unit->tier allocation map plus per-unit predicted damages. The map
still needs the allocator's projection (pin law + exact sizing) —
see main.py --policy.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy_common import allocator_groups, pooled_features  # noqa: E402


def load_policy(path):
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from safetensors import safe_open

    sd = load_file(path)
    with safe_open(path, framework="pt") as f:
        meta = json.loads(f.metadata()["meta"])
    hidden = int(meta["hidden"])
    nin = len(meta["feature_order"])
    net = nn.Sequential(
        nn.Linear(nin, hidden), nn.Mish(), nn.Dropout(0.0),
        nn.Linear(hidden, hidden), nn.Mish(), nn.Dropout(0.0),
    )
    head_t = nn.Linear(hidden, len(meta["classes"]))
    head_d = nn.Linear(hidden, 1)

    def strip(prefix, module):
        out = {}
        for pref in (prefix + "/", prefix + "."):
            for k, v in sd.items():
                if k.startswith(pref):
                    out[k[len(pref):]] = v
        return out

    net.load_state_dict(strip("trunk", net))
    head_t.load_state_dict(strip("head_tier", head_t))
    head_d.load_state_dict(strip("head_dmg", head_d))
    head_m = None
    if any(k.startswith("head_metrics") for k in sd):
        n_met = len(meta.get("metric_names", [])) or 4
        head_m = nn.Linear(hidden, n_met)
        head_m.load_state_dict(strip("head_metrics", head_m))
    for m in (net, head_t, head_d, head_m):
        if m is not None:
            m.eval()
    return (net, head_t, head_d, head_m), meta


def predict_map(artifact_path, features_path, model_path, imatrix_path,
                target_mib, bundle=None, risk_mode="mean"):
    """Returns (groups, tiers, dmg, prep, model, imp, tied).

    tiers/dmg are dicts keyed by unit tag. `bundle` optionally carries
    a precomputed allocator_groups() result for the same model/imatrix
    (exam harnesses evaluating many budgets/artifacts)."""
    import torch

    (net, head_t, head_d, head_m), meta = load_policy(artifact_path)
    if bundle is None:
        groups, model, imp, tied, prep = allocator_groups(model_path,
                                                          imatrix_path)
    else:
        groups, model, imp, tied, prep = bundle
    X36, present, z = pooled_features(features_path, groups)
    if 0 in present:
        # match training exactly: pooled_features zero-fills units with
        # no feature rows (e.g. ssm conv tensors absent from old
        # feature builds); the net saw the same zeros in training.
        bad = [groups[i]["tag"] for i, p in enumerate(present) if p == 0]
        print(f"policy: WARN {len(bad)} unit(s) without feature rows "
              f"(zero-filled as in training): {bad[:5]}", flush=True)
    # align columns by name to the artifact's feature order (a v53
    # features file simply lacks the embd indicators -> zeros there)
    have = [str(x) for x in z["feature_names"]]
    want = meta["feature_order"][:X36.shape[1]] if X36.shape[1] <= len(
        meta["feature_order"]) else meta["feature_order"]
    base = np.zeros((len(groups), len(meta["feature_order"]) - 3))
    for j, name in enumerate(want):
        if name in have:
            base[:, j] = X36[:, have.index(name)]
    bf16_raw = sum(g["padded_ne"] for g in groups) * 2.0 / 1048576.0
    ratio = target_mib / bf16_raw if bf16_raw > 0 else 0.0
    extra = np.array([[ratio, np.log10(max(target_mib, 1.0)),
                       np.log10(g["padded_ne"] + 1)] for g in groups])
    X = np.hstack([base, extra])
    mu = np.array(meta["input_mu"])
    sd = np.array(meta["input_sd"])
    Xs = np.clip((X - mu) / np.where(sd < 1e-6, 1.0, sd), -10.0, 10.0)
    with torch.no_grad():
        h = net(torch.tensor(Xs, dtype=torch.float32))
        cls = head_t(h).argmax(1).numpy()
        z_d = head_d(h).squeeze(-1).numpy()
        dmg = z_d * meta["dmg_sd"] + meta["dmg_mu"]
        z_m = head_m(h).numpy() if head_m is not None else None
    tiers = {g["tag"]: meta["classes"][int(c)] for g, c in zip(groups, cls)}
    if risk_mode == "multi" and z_m is not None:
        # v533.1 test: composite standardized risk from every metric head.
        # Columns: damage_kld_max, damage_kld_median, damage_dp_rms,
        # damage_same_top (higher same-top is GOOD -> negative weight).
        # Greedy repair only compares risk/byte ratios, so a common positive
        # multiplicative scale is irrelevant; exp() keeps values positive.
        comp = (z_d
                + 0.5 * z_m[:, 0] + 0.5 * z_m[:, 1]
                + 0.3 * z_m[:, 2] - 0.3 * z_m[:, 3])
        risk = np.exp(comp - float(comp.max()))
        dmgs = {g["tag"]: float(v) for g, v in zip(groups, risk)}
    else:
        dmgs = {g["tag"]: float(v) for g, v in zip(groups, dmg)}
    return groups, tiers, dmgs, prep, model, imp, tied


def predict_damages(artifact_path, features_path, model_path,
                    imatrix_path, target_mib):
    """Damage-head-only table (netpred-compatible {unit: damage})."""
    _g, _t, dmgs, _p, _m, _i, _td = predict_map(
        artifact_path, features_path, model_path, imatrix_path, target_mib)
    return dmgs


def project(groups, tiers, dmgs, prep, imp, model, target_mib,
            pin_small=5.0, pin_small_tier="Q8_0", tier_cap=None):
    """Allocation map -> exact tensor->tier assignments.

    The policy map decides tiers for ordinary groups (embd/output
    included — that is the point of v5.3.2). Binary law overrides
    afterwards, exactly as in the classic allocator: F32-forced 1D
    tensors, router pins (F16), MTP deploy tier, and pin-small
    (non-embd tensors below the MiB threshold). Residual size error
    is repaired by single-rung steps on the predicted damage/byte
    ordering (damage head), respecting per-class ceilings."""
    from classifier import K_QUANTS, _size_mib
    from constants import (CLASS_MAX_TIER, EMBD_PIN_TYPES, MTP_DEPLOY_TIER,
                           ROUTER_PIN_TYPES, TIER_ORDER, get_tensor_class,
                           get_tensor_type, is_mtp_tensor)
    from policy_common import size_of

    ladder = list(TIER_ORDER) + (["F16"] if "F16" not in TIER_ORDER else [])
    lidx = {t: i for i, t in enumerate(ladder)}
    ne_map = prep["ne_map"]
    pne_map = prep["padded_ne_map"]
    f32_map = prep["f32_map"]
    has_mtp = bool(model.get("features", {}).get("has_mtp", False))
    n_layers = prep["n_layers"]

    def ttype(n):
        return imp.get(n, {}).get("type", get_tensor_type(n))

    fixed = {}
    for n in ne_map:
        tt = ttype(n)
        if f32_map.get(n, False):
            fixed[n] = "F32"
        elif tt in ROUTER_PIN_TYPES:
            fixed[n] = "F16"
        elif has_mtp and is_mtp_tensor(n, n_layers):
            fixed[n] = MTP_DEPLOY_TIER
        elif tt not in EMBD_PIN_TYPES \
                and ne_map.get(n, 0) * 2.0 / 1048576 < pin_small:
            fixed[n] = pin_small_tier

    assignments = dict(fixed)
    gstate = []
    for g in groups:
        movable = [n for n in g["tensors"] if n not in fixed]
        if not movable:
            continue
        tier = tiers.get(g["tag"], "Q4_K")
        if tier not in lidx:
            tier = "Q4_K"
        ceil = CLASS_MAX_TIER.get(get_tensor_class(ttype(movable[0])),
                                  "Q8_0")
        if tier_cap is not None and lidx.get(tier_cap, 99) < lidx[ceil]:
            ceil = tier_cap
        if lidx[tier] > lidx.get(ceil, len(ladder) - 1):
            tier = ceil
        for n in movable:
            assignments[n] = tier
        gstate.append({"tag": g["tag"], "movable": movable, "tier": tier,
                       "ceil_idx": lidx.get(ceil, len(ladder) - 1),
                       "dmg": dmgs.get(g["tag"], 0.0)})

    def gbytes(gs, tier):
        tot = 0.0
        for n in gs["movable"]:
            pne = pne_map.get(n, ne_map.get(n, 0))
            tot += _size_mib(tier, pne if tier in K_QUANTS
                             else ne_map.get(n, 0), False)
        return tot

    def step(gs, delta):
        i = lidx[gs["tier"]] + delta
        gs["tier"] = ladder[i]
        for n in gs["movable"]:
            assignments[n] = gs["tier"]

    size = size_of(assignments, prep)
    # Q4 floor protection: when the target still fits the all-Q4_K map plus
    # mandatory pins, repair must undo upgrades first and never push a unit
    # below Q4_K. Sub-Q4 rungs are only for budgets under the Q4 floor
    # (same rule the classic allocator enforces; without this the greedy
    # damage/byte repair barbellizes a few cheap units into IQ1/IQ2 even at
    # comfortable budgets — observed on Qwen3.5-9B @5500, floor ~4946 MiB).
    q4_floor_size = size_of(fixed, prep) + sum(gbytes(gs, "Q4_K") for gs in gstate)
    floor_idx = lidx["Q4_K"] if target_mib >= q4_floor_size - 1.0 else 0
    for _ in range(4000):
        if size > target_mib:
            best = best_score = best_delta = best_step = None
            for gs in gstate:
                i = lidx[gs["tier"]]
                if i <= floor_idx:
                    continue
                # Some rungs save nothing (Q4_K -> IQ4_NL is 72.0 -> 72.0
                # MiB on a 128M-element expert tensor); a single-rung view
                # walls the repair off from every saving rung below.
                # Jump to the nearest rung with cumulative saving > 0,
                # never crossing the Q4 floor.
                saved = 0.0
                j = i
                while j > floor_idx:
                    j -= 1
                    saved = gbytes(gs, gs["tier"]) - gbytes(gs, ladder[j])
                    if saved > 0:
                        break
                if saved <= 0:
                    continue
                score = gs["dmg"] / saved
                if best_score is None or score < best_score:
                    best, best_score = gs, score
                    best_delta, best_step = saved, j - i
            if best is None:
                break
            step(best, best_step)
            size -= best_delta
        elif size < target_mib * 0.995:
            best = best_score = best_delta = best_step = None
            for gs in gstate:
                i = lidx[gs["tier"]]
                added = 0.0
                j = i
                while j + 1 <= gs["ceil_idx"] and j + 1 < len(ladder):
                    j += 1
                    added = gbytes(gs, ladder[j]) - gbytes(gs, gs["tier"])
                    if added > 0:
                        break
                if added <= 0:
                    continue
                score = gs["dmg"] / added
                if best_score is None or score > best_score:
                    best, best_score = gs, score
                    best_delta, best_step = added, j - i
            if best is None:
                break
            step(best, best_step)
            size += best_delta
        else:
            break
    return assignments, pne_map
