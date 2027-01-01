#!/usr/bin/env python3
"""Regression test for project() size repair hitting a zero-saving rung.

Q4_K -> IQ4_NL saves exactly nothing on a 128M-element tensor
(72.0 -> 72.0 MiB), so a single-rung repair view walls the policy
projection off from every saving rung below Q4_K: at targets under
the all-Q4 base size it returned the Q4 map unchanged and main.py
aborted with "base size ... already exceeds target" (found on
Zaya1.5 @2500/3000 dry-runs, 2026-12-30).

    python tests/test_project_repair.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from policy_common import size_of  # noqa: E402
from policy_predict import project  # noqa: E402

NE = 134_217_728  # 128M elements: Q4_K and IQ4_NL both price at 72.0 MiB


def _prep():
    return {"ne_map": {"w": NE}, "padded_ne_map": {"w": NE},
            "f32_map": {"w": False}, "n_layers": 1}


def test_repair_crosses_zero_saving_rung():
    groups = [{"tag": "ffn_gate_up_exps@0", "tensors": ["w"]}]
    tiers = {"ffn_gate_up_exps@0": "Q4_K"}
    dmgs = {"ffn_gate_up_exps@0": 0.001}
    prep = _prep()
    assignments, _ = project(groups, tiers, dmgs, prep, {}, {}, 40.0,
                             pin_small=0.0)
    size = size_of(assignments, prep)
    assert size <= 40.0, (assignments, size)
    assert assignments["w"] != "Q4_K", assignments


def test_q4_floor_holds_when_target_above_floor():
    # 128M elements: Q4_K ~72 MiB, Q8_0 ~136 MiB. Target 100 is above the
    # all-Q4 floor, so an over-budget Q8 unit must stop at Q4_K, never
    # descend into IQ rungs (observed barbell on Qwen3.5-9B @5500).
    groups = [{"tag": "ffn_down@0", "tensors": ["w"]}]
    tiers = {"ffn_down@0": "Q8_0"}
    dmgs = {"ffn_down@0": 0.001}
    prep = _prep()
    assignments, _ = project(groups, tiers, dmgs, prep, {}, {}, 100.0,
                             pin_small=0.0)
    # The exact resting rung depends on Q5/Q6 sizes, but it must never
    # cross the Q4 floor into an IQ type.
    assert assignments["w"] in {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}, assignments["w"]


if __name__ == "__main__":
    test_repair_crosses_zero_saving_rung()
    test_q4_floor_holds_when_target_above_floor()
    print("test_project_repair: ok")
