"""Recovery v0.2.

Problems found in v0.1 (demonstrated in tests/backtest, not assumed):
1. The weighted sum of z-scores is not unit-variance (weights sum to 1; with
   weakly correlated inputs the SD is ~0.6), so 100*Phi(z) compresses toward
   50 and the 34/67 cut-offs fire far less often than intended.
2. Symmetric treatment: an abnormally *high* respiration rate is bad, but an
   abnormally *low* one is not "extra recovery"; likewise sleeping longer than
   need is not extra recovery. Single noisy high SDNN samples inflate scores.
3. Sleep-performance-z mixes sleep-debt into "need", double counting.

v0.2:
  c_hrv  = clip(+z(ln SDNN night), lo, hi)
  c_rhr  = clip(-z(RHR), lo, hi)
  c_resp = clip(-max(0, z(resp)), lo, 0)            (one-sided)
  c_slp  = clip((TST/need - 1)/0.15, lo, 0)         (one-sided)
  C      = sum w_i c_i / sum w_i   over available components
  zC     = robust z of C against the person's own prior composites (>=14 d)
  recovery = 100 * Phi(zC)     -> 50 % = an ordinary day for *this* person,
  and by construction about 1/3 of days fall in each zone.
"""
from __future__ import annotations

import math
from typing import Sequence

from .baseline import Baseline
from .config import RecoveryParams
from .stats import clip, norm_cdf, robust_center_scale


def components(z_hrv: float | None, z_rhr: float | None, z_resp: float | None,
               tst_min: float | None, need_min: float, rp: RecoveryParams,
               z_shr: float | None = None) -> dict[str, float]:
    c = {}
    hi1 = 0.0 if rp.one_sided else rp.clip_high
    if z_hrv is not None:
        c["hrv"] = clip(z_hrv, rp.clip_low, rp.clip_high)
    if z_rhr is not None:
        c["rhr"] = clip(-z_rhr, rp.clip_low, rp.clip_high)
    if z_resp is not None:
        c["resp"] = clip(-max(0.0, z_resp) if rp.one_sided else -z_resp, rp.clip_low, hi1)
    if tst_min is not None and need_min > 0:
        c["sleep"] = clip((tst_min / need_min - 1.0) / rp.sleep_ratio_per_sd, rp.clip_low, hi1)
    if z_shr is not None and rp.w_sleep_hr > 0:
        c["sleep_hr"] = clip(-z_shr, rp.clip_low, rp.clip_high)
    return c


def hrv_reliability_factor(prior_within_var, prior_night_means, n_today: int) -> float | None:
    """BLUP shrinkage s2/(s2 + m2/n): m2 = pooled within-night variance of ln samples,
    s2 = between-night variance of nightly means minus the part explained by m2."""
    wv = [v for v in prior_within_var if v is not None]
    nm = [v for v in prior_night_means if v is not None]
    if len(wv) < 5 or len(nm) < 10 or n_today <= 0:
        return None
    wv.sort()
    m2 = wv[len(wv) // 2]
    mu = sum(nm) / len(nm)
    tot = sum((x - mu) ** 2 for x in nm) / (len(nm) - 1)
    s2 = max(0.1 * tot, tot - m2 / 3.0)      # 3 ~ typical samples per night
    return s2 / (s2 + m2 / n_today)


def composite(comps: dict[str, float], rp: RecoveryParams) -> float | None:
    if "hrv" not in comps and "rhr" not in comps:
        return None      # no autonomic signal -> no recovery score
    w = {"hrv": rp.w_hrv, "rhr": rp.w_rhr, "resp": rp.w_resp, "sleep": rp.w_sleep, "sleep_hr": rp.w_sleep_hr}
    tot = sum(w[k] for k in comps)
    return sum(w[k] * comps[k] for k in comps) / tot


def calibrate(c: float, prior: Sequence[float], comps: dict[str, float], rp: RecoveryParams):
    """Return (recovery %, method)."""
    prior = [p for p in prior if p is not None]
    if len(prior) >= rp.calib_min_history:
        center, scale = robust_center_scale(prior, 0.05)
        return 100.0 * norm_cdf((c - center) / scale), "self_calibrated"
    w = {"hrv": rp.w_hrv, "rhr": rp.w_rhr, "resp": rp.w_resp, "sleep": rp.w_sleep, "sleep_hr": rp.w_sleep_hr}
    ks = list(comps)
    tot = sum(w[k] for k in ks)
    ws = [w[k] / tot for k in ks]
    var = sum(x * x for x in ws) + 2 * rp.assumed_corr * sum(
        ws[i] * ws[j] for i in range(len(ws)) for j in range(i + 1, len(ws)))
    return 100.0 * norm_cdf(c / math.sqrt(var)), "analytic_variance"


def zone(rec: float | None, rp: RecoveryParams) -> str | None:
    if rec is None:
        return None
    return "green" if rec >= rp.green else "red" if rec < rp.red else "yellow"
