"""Nocturnal HRV (Apple SDNN) handling.

Evidence used:
* log-transform before averaging / z-scoring: HRV is right-skewed (Plews et al.
  2012, 2013 used lnRMSSD; same logic applies to SDNN).
* single-day values are noisy -> 7-day rolling mean (>= 3 valid days, Plews et
  al. 2014) compared with a "normal range" of baseline +/- 0.5 x SD (smallest
  worthwhile change; Plews 2012, Javaloyes 2019 HRV-guided training RCT).
* Apple's SDNN comes from ~1-min PPG windows; it is NOT comparable with
  WHOOP/Oura RMSSD and must only be compared with itself.
"""
from __future__ import annotations

from typing import Sequence

from .baseline import Baseline, rolling_mean
from .stats import sd


def hrv7(ln_series: Sequence[float | None], i: int) -> float | None:
    return rolling_mean(ln_series, i, 7, 3)


def hrv7_band_status(ln_series: Sequence[float | None], i: int, base: Baseline,
                     swc_factor: float = 0.5) -> tuple[str | None, float | None, tuple | None]:
    """Compare the 7-day mean with baseline centre +/- swc_factor*scale."""
    m7 = hrv7(ln_series, i)
    if m7 is None or base.status == "none" or base.center is None:
        return None, m7, None
    lo, hi = base.center - swc_factor * base.scale, base.center + swc_factor * base.scale
    st = "below" if m7 < lo else "above" if m7 > hi else "within"
    return st, m7, (lo, hi)


def hrv_cv7(ln_series: Sequence[float | None], i: int) -> float | None:
    vals = [v for v in ln_series[max(0, i - 6): i + 1] if v is not None]
    return sd(vals) if len(vals) >= 3 else None   # SD of ln values ~ CV
