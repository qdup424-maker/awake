"""Training load.

* Banister TRIMP integrated sample-by-sample:
      TRIMP = sum dt_min * x * 0.64 * exp(k * x),  x = (HR-HRrest)/(HRmax-HRrest)
  k = 1.92 (men) / 1.67 (women) (Banister 1991; Morton 1990). GoldenCheetah
  (GPL; read, not copied) applies the formula to the *average* HR of a ride;
  because exp() is convex, that underestimates interval sessions, so v0.2
  integrates per sample and does not bridge HR gaps > max_gap_s.
* Edwards TRIMP (Edwards 1993) is computed too, for continuity with v0.1.
* sRPE = CR-10 RPE x minutes (Foster 2001), valid across modalities including
  resistance training (Day 2004). For strength sessions wrist HR underestimates
  load, so session load = max(HR-TRIMP, c x sRPE) (v0.1 rule, kept).
* ATL/CTL = exponentially weighted daily load, tau 7/42 d (Banister
  impulse-response simplification, as in GoldenCheetah PMCData.cpp).
* ACWR (ATL/CTL) is reported as a *descriptive spike indicator only*; its use
  for injury prediction is not supported (Impellizzeri 2020; Lolli 2019).
* Foster monotony = mean/SD of 7-day load; strain = weekly load x monotony.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Sequence

from .config import LoadParams, UserProfile
from .stats import mean, sd

EDWARDS_ZONES = [(0.5, 0.6, 1), (0.6, 0.7, 2), (0.7, 0.8, 3), (0.8, 0.9, 4), (0.9, 10.0, 5)]


def hr_max_estimate(profile: UserProfile, observed_peaks: Sequence[float] = ()) -> tuple[float, str]:
    if profile.hr_max_measured:
        return float(profile.hr_max_measured), "measured"
    if profile.age:
        tanaka = 208.0 - 0.7 * profile.age      # Tanaka 2001, SEE ~ 10 bpm
        peaks = sorted(observed_peaks, reverse=True)
        # second-highest sustained workout peak guards against single artefacts
        if len(peaks) >= 2 and peaks[1] > tanaka:
            return peaks[1], "observed>tanaka"
        return tanaka, "tanaka"
    peaks = sorted(observed_peaks, reverse=True)
    if len(peaks) >= 2:
        return max(185.0, peaks[1]), "observed_floor185"
    return 190.0, "default190"


def _k(profile: UserProfile, lp: LoadParams) -> float:
    return lp.k_male if profile.sex == "male" else lp.k_female if profile.sex == "female" else lp.k_unknown


def integrate_hr(hr: Sequence[tuple[datetime, float]], start: datetime, end: datetime,
                 hr_rest: float, hr_max: float, k: float, lp: LoadParams) -> dict:
    """Return Banister & Edwards TRIMP, HR coverage, sustained peak (30 s)."""
    total_s = max(1.0, (end - start).total_seconds())
    pts = sorted(hr)
    ban = edw = covered = 0.0
    for idx, (t, v) in enumerate(pts):
        if idx + 1 < len(pts):
            dt = (pts[idx + 1][0] - t).total_seconds()
            if dt > lp.max_gap_s:
                dt = 5.0          # gap: this sample represents ~5 s, the gap stays uncovered
        else:
            dt = 5.0
        covered += dt
        dm = dt / 60.0
        x = (v - hr_rest) / (hr_max - hr_rest) if hr_max > hr_rest else 0.0
        x = min(max(x, 0.0), 1.0)
        ban += dm * x * 0.64 * math.exp(k * x)
        frac = v / hr_max
        for lo, hi, w in EDWARDS_ZONES:
            if lo <= frac < hi:
                edw += dm * w
                break
    peak30 = None
    if pts:
        vals = [v for _, v in pts]
        win = max(1, min(len(vals), 6))
        peak30 = max(sum(vals[i:i + win]) / win for i in range(len(vals) - win + 1))
    return {"banister": ban, "edwards": edw, "coverage": min(1.0, covered / total_s),
            "peak30": peak30, "mean_hr": mean([v for _, v in pts]) if pts else None}


def avg_hr_trimp(mean_hr: float, minutes: float, hr_rest: float, hr_max: float, k: float) -> float:
    x = min(max((mean_hr - hr_rest) / (hr_max - hr_rest), 0.0), 1.0)
    return minutes * x * 0.64 * math.exp(k * x)


def session_load(trimp: float, coverage: float, minutes: float, rpe: float | None,
                 is_strength: bool, c: float, lp: LoadParams) -> tuple[float, str]:
    srpe = rpe * minutes * c if rpe is not None else None
    if coverage < lp.min_hr_coverage:
        if srpe is not None:
            return srpe, "srpe_only(low_hr_coverage)"
        return trimp, "hr_low_coverage"
    if is_strength:
        if srpe is not None:
            return max(trimp, srpe), "max(hr,srpe)"
        return trimp, "hr_only(strength_underestimated)"
    return trimp, "hr"


def ewma_step(prev: float, x: float, tau: float) -> float:
    a = math.exp(-1.0 / tau)
    return prev * a + x * (1.0 - a)


def monotony_strain(last7: Sequence[float]) -> tuple[float | None, float | None]:
    if len(last7) < 7:
        return None, None
    m, s = mean(last7), sd(last7)
    if not s:
        return None, None
    return m / s, sum(last7) * (m / s)


def display21(trimp: float, k21: float | None) -> float | None:
    """v0.1 0-21 display: 21*(1-exp(-TRIMP/k)), k = mean daily TRIMP / 0.65."""
    if k21 is None or k21 <= 0:
        return None
    return 21.0 * (1.0 - math.exp(-trimp / k21))


def inverse_display21(d: float, k21: float) -> float:
    d = min(d, 20.999)
    return -k21 * math.log(1.0 - d / 21.0)


def acwr_cap(atl: float, ctl: float, lp: LoadParams) -> float | None:
    """Largest load today keeping ATL'/CTL' <= ramp cap."""
    a, c = math.exp(-1 / lp.atl_tau), math.exp(-1 / lp.ctl_tau)
    den = (1 - a) - lp.acwr_ramp_cap * (1 - c)
    if den <= 0:
        return None
    return max(0.0, (lp.acwr_ramp_cap * ctl * c - atl * a) / den)
