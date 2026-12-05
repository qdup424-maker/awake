"""Plausibility filtering. Rejected values are counted and reported, never silently dropped."""
from __future__ import annotations

from collections import Counter

from .. import models as M
from ..config import QualityParams

RANGE_ATTR = {M.RHR: "rhr", M.HRV: "hrv_sdnn", M.RESP: "resp", M.SPO2: "spo2",
              M.HR: "hr", M.TEMP: "wrist_temp"}


def filter_plausible(samples: list[M.Sample], q: QualityParams):
    kept, rejected = [], Counter()
    for s in samples:
        attr = RANGE_ATTR.get(s.kind)
        if attr is not None:
            lo, hi = getattr(q, attr)
            v = float(s.value)
            if not (lo <= v <= hi):
                rejected[s.kind] += 1
                continue
        if s.kind in M.CUMULATIVE_KINDS and float(s.value) < 0:
            rejected[s.kind] += 1
            continue
        if s.end < s.start:
            rejected[s.kind] += 1
            continue
        kept.append(s)
    return kept, dict(rejected)
