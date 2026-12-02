# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sparsekv-hyperqwen contributors
"""Deep-prefix selected prefill (SPARSE_TIER_SUFFIX_MIN_PREFIX) CPU tests: knob parsing and defaults (off), the
per-chunk path decision, and the segment plan of the shipped knob set. Numerical quality was validated on cards
(docs/v13-shelf-guard.md)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from sparsekv import tier_connector as tc  # noqa: E402

fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


KN = ("SPARSE_TIER_SUFFIX_SPARSE", "SPARSE_TIER_SUFFIX_MIN_PREFIX", "SPARSE_TIER_SUFFIX_UMAX", "SPARSE_TIER_SUFFIX_WIN",
      "SPARSE_TIER_SUFFIX_QSUB", "SPARSE_TIER_SUFFIX_KSEL", "SPARSE_TIER_SUFFIX_SEG", "SPARSE_TIER_SUFFIX_SEG_LAST",
      "SPARSE_TIER_SUFFIX_SEG_Q")
for k in KN:
    os.environ.pop(k, None)
c = tc.suffix_cfg()
check(c["min_prefix"] == 0 and c["umax"] == 262144 and c["qsub"] == 1 and c["win"] == 0, "defaults: deep-prefix path off")
C = 3136
check(not tc.suffix_follow_up(240000, 8000, C, 8000, c), "off: an 8K chunk at 232K depth stays dense (> S4 max)")
check(tc.suffix_follow_up(240000, 1000, C, 1000, c) == (1000 <= c["max"]), "off: S4 rule unchanged for short follow-ups")
ship = dict(SPARSE_TIER_SUFFIX_SPARSE="1", SPARSE_TIER_SUFFIX_MIN_PREFIX="100000", SPARSE_TIER_SUFFIX_UMAX="65536",
            SPARSE_TIER_SUFFIX_KSEL="32768", SPARSE_TIER_SUFFIX_SEG="1024", SPARSE_TIER_SUFFIX_WIN="1024",
            SPARSE_TIER_SUFFIX_QSUB="8", SPARSE_TIER_SUFFIX_SEG_LAST="128", SPARSE_TIER_SUFFIX_SEG_Q="64")
os.environ.update(ship)
c = tc.suffix_cfg()
check(tc.suffix_sparse_enabled() and c["min_prefix"] == 100000 and c["qsub"] == 8 and c["ksel"] == 32768,
      "ship knobs parsed")
check(tc.suffix_follow_up(240000, 16000, C, 16000, c), "on: a 16K chunk at 224K depth takes the sparse path")
check(not tc.suffix_follow_up(90000, 4000, C, 4000, c), "on: below 100K depth stays dense")
check(not tc.suffix_follow_up(240000, 16000, C, 70000, c), "on: request with > umax uncached tokens stays dense")
check(tc.suffix_follow_up(110000, 864, C, 40000, c), "on: every chunk of a long returning turn past 100K is sparse")
segs = tc.suffix_segments(4096, c)
check(sum(segs) == 4096 and segs[-2:] == [64, 64] and max(segs) == 1024, f"segment plan for a 4K chunk: {segs}")
for k in KN:
    os.environ.pop(k, None)
print("ALL OK" if not fails else f"FAILED: {len(fails)}")
sys.exit(1 if fails else 0)
