#!/usr/bin/env python3
"""Regression test for build_groups group-id collision (issue #3).

`build_groups` keeps the enumerate index for tied groups but skips
empty ones (all members outside the pool, e.g. pinned tensors).
The free names then got ids from len(group_registry), which can
collide with an existing id when a skipped group left a gap.
A colliding id made the later group overwrite an earlier one,
so the overwritten tensors silently stayed at the floor and
never reached the upgrade queue.

    python tests/test_build_groups.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from classifier import build_groups  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_issue_example():
    tied = [["blk.0.ffn_gate_inp.weight"], ["a"], ["b"]]
    pool = {"a", "b", "norm"}
    ne = {n: 1 for n in pool}
    groups = build_groups(tied, pool, ne, ne)
    assigned = [n for g in groups.values() for n in g[0]]
    check(sorted(assigned) == sorted(pool),
          "issue example lost a tensor: %r" % (assigned,))
    ids = sorted(groups)
    check(ids == list(range(ids[0], ids[-1] + 1)),
          "group ids not dense: %r" % (ids,))


def test_no_skip_case_unchanged():
    tied = [["a", "b"], ["c"]]
    pool = {"a", "b", "c"}
    ne = {n: 1 for n in pool}
    groups = build_groups(tied, pool, ne, ne)
    assigned = sorted(n for g in groups.values() for n in g[0])
    check(assigned == ["a", "b", "c"], assigned)
    check(sorted(groups) == [0, 1], sorted(groups))


if __name__ == "__main__":
    test_issue_example()
    test_no_skip_case_unchanged()
    print("test_build_groups: ok")
