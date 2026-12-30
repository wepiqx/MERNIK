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


if __name__ == "__main__":
    test_repair_crosses_zero_saving_rung()
    print("test_project_repair: ok")
