"""v0.2 walk-forward engine.

For each day i, only data dated <= i is read and every baseline uses days < i.
State (sleep debt, CuSum, ATL/CTL, recovery-calibration history) only moves
forward. Therefore results for day i never change when later days are appended
— this is verified by a truncation-invariance test.
"""
from __future__ import annotations

import math
from statistics import median as _median
from typing import Sequence
from zoneinfo import ZoneInfo

from . import __version__
from . import anomaly as A
from . import fatigue as F
from . import hrv as H
from . import load as L
from . import recovery as R
from . import sleep as S
from . import targets as T
from .baseline import baseline_at, rolling_mean
from .config import Params, UserProfile
from .models import DailyInputs


def _plan_for(profile: UserProfile, day) -> str | None:
    p = profile.plan or {}
    return p.get(str(day.weekday())) or p.get(day.strftime("%a").lower())


def run_v02(days: Sequence[DailyInputs], profile: UserProfile, params: Params) -> list[dict]:
    tz = ZoneInfo(profile.timezone)
    bp, sp, rp, lp, ap = params.baseline, params.sleep, params.recovery, params.load, params.anomaly
    n = len(days)
    ln_hrv = [d.hrv_ln_night if rp.hrv_log else d.hrv_sdnn_mean for d in days]
    hrv_floor = bp.floor_ln_hrv if rp.hrv_log else 2.0
    hrv_wvar = [d.hrv_ln_var for d in days]
    rhr = [d.rhr for d in days]
    resp = [d.resp for d in days]
    temp = [d.wrist_temp for d in days]
    shr = [d.sleep_hr_median for d in days]
    comp_hist: list[float | None] = [None] * n
    loads: list[float] = [0.0] * n
    grids = [None] * n
    band_hist: list[str | None] = []
    peaks: list[float] = []
    srpe_pairs: list[float] = []
    debt = cusum = atl = ctl = 0.0
    ctl_days = 0
    prev_flags: list[str] = []
    prev_fz: dict = {}
    out = []

    def B(series, floor, i):
        return baseline_at(series, i, bp.window_days, floor, bp.min_n_provisional, bp.min_n_formal)

    for i, d in enumerate(days):
        res: dict = {"date": d.day.isoformat(), "version": __version__, "params_hash": params.params_hash}
        b_hrv, b_rhr = B(ln_hrv, hrv_floor, i), B(rhr, bp.floor_rhr, i)
        b_resp, b_temp = B(resp, bp.floor_resp, i), B(temp, bp.floor_temp, i)
        b_shr = B(shr, bp.floor_sleep_hr, i)
        z_hrv, z_rhr, z_resp = b_hrv.z(ln_hrv[i]), b_rhr.z(rhr[i]), b_resp.z(resp[i])
        z_temp, z_shr = b_temp.z(temp[i]), b_shr.z(shr[i])
        res["baseline"] = {k: {"center": b.center, "scale": b.scale, "n": b.n, "status": b.status}
                           for k, b in (("ln_hrv", b_hrv), ("rhr", b_rhr), ("resp", b_resp),
                                        ("wrist_temp", b_temp), ("sleep_hr", b_shr))}
        res["z"] = {"hrv": z_hrv, "rhr": z_rhr, "resp": z_resp, "temp": z_temp, "sleep_hr": z_shr}
        res["raw"] = {"ln_hrv": ln_hrv[i], "hrv_sdnn": d.hrv_sdnn_mean, "hrv_n": d.hrv_n, "rhr": rhr[i],
                      "resp": resp[i], "wrist_temp": temp[i], "sleep_hr": shr[i], "spo2_mean": d.spo2_mean,
                      "spo2_min": d.spo2_min, "steps": d.steps, "tst_min": d.tst_min, "naps_min": d.naps_min,
                      "worn": d.worn}

        # ---------------- sleep ----------------
        need = profile.sleep_need_min
        slept = None
        if d.main_sleep is not None or d.naps_min > 0:
            slept = (d.tst_min or 0.0) + d.naps_min
        debt = S.update_debt(debt, need, slept, sp)
        grids[i] = S.sleep_state_grid(d.all_asleep_intervals, d.day, tz) if d.main_sleep else None
        sri_val = S.sri(grids[max(0, i - sp.sri_window_days + 1): i + 1], sp.sri_min_pairs)
        eff = d.main_sleep.efficiency if d.main_sleep else None
        sscore, scomp = S.sleep_score(d.tst_min, need, sri_val, eff, sp)
        res["sleep"] = {"need_min": need, "debt_min": debt, "target_tonight_min": S.target_tonight(need, debt, sp),
                        "sri": sri_val, "efficiency": eff, "score": sscore, "components": scomp,
                        "stages_min": d.main_sleep.stages_min if d.main_sleep else None,
                        "start": d.main_sleep.start.astimezone(tz).isoformat() if d.main_sleep else None,
                        "end": d.main_sleep.end.astimezone(tz).isoformat() if d.main_sleep else None}

        # ---------------- recovery ----------------
        z_hrv_rec, rel = z_hrv, None
        if rp.hrv_reliability and z_hrv is not None and rp.hrv_log:
            lo_ = max(0, i - bp.window_days)
            rel = R.hrv_reliability_factor(hrv_wvar[lo_:i], ln_hrv[lo_:i], d.hrv_n)
            if rel is not None:
                z_hrv_rec = z_hrv * rel
        comps = R.components(z_hrv_rec, z_rhr, z_resp, d.tst_min, need, rp, z_shr)
        c = R.composite(comps, rp)
        comp_hist[i] = c
        rec = method = None
        if c is not None:
            rec, method = R.calibrate(c, comp_hist[max(0, i - bp.window_days): i], comps, rp)
        statuses = [b.status for b, key in ((b_hrv, "hrv"), (b_rhr, "rhr")) if key in comps]
        if rec is None:
            rstatus = "none"
        elif all(s == "ok" for s in statuses) and method == "self_calibrated" and "hrv" in comps:
            rstatus = "ok"
        else:
            rstatus = "provisional"
        res["recovery"] = {"score": rec, "zone": R.zone(rec, rp) if rstatus != "none" else None,
                           "status": rstatus, "method": method, "composite": c, "components": comps,
                           "hrv_reliability": rel}

        # ---------------- HRV trend ----------------
        band, m7, rng = H.hrv7_band_status(ln_hrv, i, b_hrv)
        band_prev = band_hist[-1] if band_hist else None
        band_hist.append(band)
        res["hrv_trend"] = {"hrv7_ln": m7, "band": band, "range": rng, "cv7": H.hrv_cv7(ln_hrv, i)}

        # ---------------- load (morning state first) ----------------
        atl_m, ctl_m = atl, ctl
        acwr = atl_m / ctl_m if ctl_days >= lp.ctl_min_days and ctl_m > 0 else None
        hr_rest = b_rhr.center if b_rhr.center is not None else (rhr[i] if rhr[i] else 60.0)
        hr_max, hr_max_src = L.hr_max_estimate(profile, peaks)
        kk = L._k(profile, lp)
        c_srpe = _median(srpe_pairs) if len(srpe_pairs) >= 5 else lp.srpe_c_init
        sessions, day_load = [], 0.0
        for w, hr in zip(d.workouts, d.workout_hr):
            ig = L.integrate_hr(hr, w.start, w.end, hr_rest, hr_max, kk, lp)
            rpe = w.rpe if w.rpe is not None else None
            sl, how = L.session_load(ig["banister"], ig["coverage"], w.minutes, rpe, w.is_strength, c_srpe, lp)
            if rpe is not None and not w.is_strength and ig["coverage"] >= lp.min_hr_coverage and w.minutes > 0:
                srpe_pairs.append(ig["banister"] / (rpe * w.minutes))
            sessions.append({"activity": w.activity, "minutes": w.minutes, "trimp_banister": ig["banister"],
                             "trimp_edwards": ig["edwards"], "hr_coverage": ig["coverage"], "mean_hr": ig["mean_hr"],
                             "rpe": rpe, "rpe_estimated": w.rpe_estimated, "load": sl, "method": how})
            day_load += sl
        loads[i] = day_load
        prior = loads[max(0, i - 28): i]
        nz = [x for x in prior if x > 0]
        typical = _median(nz) if len(nz) >= 4 else None
        k21 = (sum(prior) / len(prior)) / lp.display_k_target if len(prior) >= 14 and sum(prior) > 0 else None
        mono, strain = L.monotony_strain(loads[max(0, i - 6): i + 1]) if i >= 6 else (None, None)
        res["load"] = {"sessions": sessions, "day_load": day_load, "load_known": d.worn,
                       "hr_rest_used": hr_rest, "hr_max_used": hr_max, "hr_max_source": hr_max_src,
                       "srpe_c": c_srpe, "atl_morning": atl_m, "ctl_morning": ctl_m, "acwr_morning": acwr,
                       "tsb_morning": ctl_m - atl_m, "display21": L.display21(day_load, k21), "k21": k21,
                       "typical_session": typical, "monotony": mono, "strain": strain}

        # ---------------- anomaly ----------------
        hr_z = [v for v in (z_rhr, z_shr) if v is not None]
        hz = sum(hr_z) / len(hr_z) if hr_z else None
        cusum = A.cusum_step(cusum, hz, ap)
        zsig = {"rhr": z_rhr, "sleep_hr": z_shr, "hrv_drop": -z_hrv if z_hrv is not None else None,
                "resp": z_resp, "temp": z_temp}
        tdelta = (temp[i] - b_temp.center) if temp[i] is not None and b_temp.center is not None and b_temp.status != "none" else None
        # RHR and sleeping HR are one physiological signal ("hr") for concordance counting
        fz = {"hr": hz, "hrv_drop": zsig["hrv_drop"], "resp": z_resp, "temp": z_temp}
        flags = A.signal_flags(fz, tdelta, ap)
        absolute = []
        if rhr[i] is not None and rhr[i] > ap.rhr_abs_high:
            absolute.append("rhr>100")
        if d.spo2_mean is not None and d.spo2_mean < ap.spo2_low:
            absolute.append("spo2_night_mean<92")
        ready = b_rhr.status == "ok" or b_hrv.status == "ok" or b_shr.status == "ok"
        lvl, reasons = A.level(flags, prev_flags, fz, cusum, absolute, ready, ap, prev_fz)
        prev_flags, prev_fz = flags, fz
        res["anomaly"] = {"level": lvl, "reasons": reasons, "flags": flags, "cusum": cusum, "temp_delta": tdelta}

        # ---------------- fatigue trend ----------------
        rhr7 = rolling_mean(rhr, i, 7, 3)
        rhr7_z = b_rhr.z(rhr7) if rhr7 is not None else None
        ftrend, fwhy = F.classify(band_hist, rhr7_z, acwr, lvl)
        res["fatigue"] = {"state": ftrend, "why": fwhy, "rhr7": rhr7, "rhr7_z": rhr7_z}

        # ---------------- target ----------------
        tgt = T.daily_target(rec, rstatus, band, band_prev, lvl, _plan_for(profile, d.day), typical,
                             atl_m, ctl_m, ctl_days, lp, rp)
        if k21 and tgt["trimp_range"]:
            tgt["display21_range"] = tuple(L.display21(x, k21) for x in tgt["trimp_range"])
        res["target"] = tgt

        # ---------------- confidence ----------------
        conf_issues = []
        if rstatus != "ok":
            conf_issues.append(f"recovery_{rstatus}")
        if d.hrv_n and d.hrv_n < 2:
            conf_issues.append("hrv_single_sample")
        if d.main_sleep is None:
            conf_issues.append("no_main_sleep")
        if any(s["method"] != "hr" for s in sessions):
            conf_issues.append("load_approximation")
        res["confidence"] = {"level": "high" if not conf_issues else "medium" if len(conf_issues) <= 1 else "low",
                             "issues": conf_issues}
        out.append(res)

        # ---------------- end-of-day state updates ----------------
        for ig_hr, w in zip(d.workout_hr, d.workouts):
            if len(ig_hr) >= 6 and w.minutes >= 10:
                vals = [v for _, v in sorted(ig_hr)]
                peaks.append(max(sum(vals[j:j + 6]) / 6 for j in range(len(vals) - 5)))
        atl = L.ewma_step(atl, day_load, lp.atl_tau)
        ctl = L.ewma_step(ctl, day_load, lp.ctl_tau)
        ctl_days += 1
    return out
