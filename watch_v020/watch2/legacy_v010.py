"""Reference re-implementation of the CURRENT algorithm (v0.1 / health-report skill v2.0).

The original ``Watch.py v0.1.0`` was not available in this environment, so this
module encodes the formulas written in the health-report skill (sections 4, 5,
10) as literally as possible. It exists only so that v0.2 can be compared with
the current method on identical inputs. When the real Watch.py is available,
plug it in through ``compare.run_legacy`` (adapter) and re-run the validation.

Where the skill text is ambiguous, the interpretation chosen is marked
``# INTERPRETATION`` and listed in docs/MIGRATION.md.
"""
from __future__ import annotations

import math
from statistics import median as _median
from typing import Sequence
from zoneinfo import ZoneInfo

from .config import Params, UserProfile
from .models import DailyInputs
from .stats import MAD_K, mad, mean, median, norm_cdf, sd

VERSION = "0.1.0-ref"


def _baseline(series: Sequence[float | None], i: int, window: int = 28):
    vals = [v for v in series[max(0, i - window): i] if v is not None]
    n = len(vals)
    if n < 2:
        return None, None, n
    mu, s = mean(vals), sd(vals)
    med, m = median(vals), mad(vals)
    # INTERPRETATION of "基线有离群值时改用中位数与 1.4826×MAD":
    # an outlier exists if any value deviates > 3 robust SD from the median.
    if m and any(abs(v - med) > 3 * MAD_K * m for v in vals):
        return med, MAD_K * m, n
    return mu, s, n


def _status(n: int) -> str:
    return "ok" if n >= 14 else "provisional" if n >= 7 else "none"


def _z(x, c, s, n):
    if x is None or c is None or not s or n < 7:
        return None
    return (x - c) / s


def _minute_set(sess, tz) -> set[int]:
    a = sess.start.astimezone(tz)
    mins = int((sess.end - sess.start).total_seconds() // 60)
    st = a.hour * 60 + a.minute
    return {(st + k) % 1440 for k in range(mins)}


def run_v01(days: Sequence[DailyInputs], profile: UserProfile, params: Params) -> list[dict]:
    tz = ZoneInfo(profile.timezone)
    n = len(days)
    hrv = [d.hrv_sdnn_mean for d in days]            # plain SDNN mean (no log) as in the skill
    rhr = [d.rhr for d in days]
    resp = [d.resp for d in days]
    temp = [d.wrist_temp for d in days]
    perf: list[float | None] = [None] * n
    rec: list[float | None] = [None] * n
    load21: list[float | None] = [None] * n
    trimp_day = [0.0] * n
    sleep_hr_pool: list[list[float]] = [d.sleep_hr_samples for d in days]
    hr_max = profile.hr_max_measured or (208 - 0.7 * profile.age if profile.age else 190.0)
    out = []
    for i, d in enumerate(days):
        r: dict = {"date": d.day.isoformat(), "version": VERSION}
        ch, sh, nh = _baseline(hrv, i)
        cr, sr, nr = _baseline(rhr, i)
        cp, spp, np_ = _baseline(resp, i)
        z_h, z_r, z_p = _z(hrv[i], ch, sh, nh), _z(rhr[i], cr, sr, nr), _z(resp[i], cp, spp, np_)

        # ---- sleep performance ----
        green_prev_tst = [days[j - 1].tst_min for j in range(max(1, i - 28), i)
                          if rec[j] is not None and rec[j] >= 67 and days[j - 1].tst_min]
        base_need = _median(green_prev_tst) if len(green_prev_tst) >= 3 else profile.sleep_need_min
        bonus = 22.5 if i > 0 and load21[i - 1] is not None and load21[i - 1] > 14 else 0.0  # INTERPRETATION: midpoint of 15-30
        debt7 = 0.0
        for j in range(max(0, i - 6), i + 1):
            if days[j].main_sleep is not None or days[j].naps_min:
                debt7 += max(0.0, base_need - (days[j].tst_min or 0.0) - days[j].naps_min)
        need = base_need + bonus + debt7 / 3.0
        comps, w = {}, {}
        if d.main_sleep is not None:
            comps["sufficiency"] = min(100.0, 100.0 * d.tst_min / need); w["sufficiency"] = 0.5
            ms = _minute_set(d.main_sleep, tz)
            ovs = []
            for j in range(max(0, i - 4), i):
                if days[j].main_sleep is not None:
                    o = _minute_set(days[j].main_sleep, tz)
                    ovs.append(len(ms & o) / len(ms | o) if ms | o else 0.0)  # INTERPRETATION: Jaccard overlap
            if ovs:
                comps["regularity"] = min(100.0, 100.0 * sum(ovs) / len(ovs)); w["regularity"] = 0.2
            eff = d.main_sleep.efficiency
            if eff is not None:
                comps["efficiency"] = min(100.0, 100.0 * eff); w["efficiency"] = 0.2
            pool = [x for j in range(max(0, i - 28), i) for x in sleep_hr_pool[j]]
            if len(pool) >= 30:
                thr = mean(pool) + 2 * sd(pool)
            elif cr is not None:
                thr = cr + 2 * (sr or 0)                        # fallback to RHR baseline
            else:
                thr = None
            if thr is not None and d.sleep_hr_samples:
                pct = 100.0 * sum(1 for x in d.sleep_hr_samples if x > thr) / len(d.sleep_hr_samples)
                comps["stress"] = max(0.0, 100.0 - pct); w["stress"] = 0.1   # INTERPRETATION
        if "sufficiency" in comps:
            perf[i] = sum(comps[k] * w[k] for k in comps) / sum(w.values())
        cs, ss, ns = _baseline(perf, i)
        z_s = _z(perf[i], cs, ss, ns)

        # ---- recovery ----
        parts = [(0.50, z_h), (0.25, -z_r if z_r is not None else None),
                 (0.10, -z_p if z_p is not None else None), (0.15, z_s)]
        avail = [(wt, z) for wt, z in parts if z is not None]
        status = _status(nh)
        if avail and z_h is not None:
            zc = sum(wt * z for wt, z in avail) / sum(wt for wt, _ in avail)  # INTERPRETATION: renormalise missing
            rec[i] = 100.0 * norm_cdf(zc)
        else:
            zc = None
        zone = None
        if rec[i] is not None and status == "ok":
            zone = "green" if rec[i] >= 67 else "red" if rec[i] < 34 else "yellow"

        # ---- load (Edwards TRIMP, 0-21) ----
        t = 0.0
        sess_out = []
        for wk, hr in zip(d.workouts, d.workout_hr):
            pts = sorted(hr)
            edw = 0.0
            for k, (ts, v) in enumerate(pts):
                dt = (pts[k + 1][0] - ts).total_seconds() if k + 1 < len(pts) else 5.0
                if dt > 120:
                    dt = 5.0
                f = v / hr_max
                zw = 1 if 0.5 <= f < 0.6 else 2 if f < 0.7 and f >= 0.6 else 3 if 0.7 <= f < 0.8 else \
                    4 if 0.8 <= f < 0.9 else 5 if f >= 0.9 else 0
                edw += dt / 60.0 * zw
            if not pts:
                edw = 0.0
            sl = edw
            if wk.is_strength and wk.rpe is not None:
                sl = max(edw, wk.rpe * wk.minutes * 0.5)
            sess_out.append({"activity": wk.activity, "trimp_edwards": edw, "load": sl})
            t += sl
        trimp_day[i] = t
        prior = trimp_day[max(0, i - 28): i]
        k = (sum(prior) / len(prior)) / 0.65 if len(prior) >= 28 and sum(prior) > 0 else None
        load21[i] = 21.0 * (1 - math.exp(-t / k)) if k else None

        # ---- target ----
        if zone == "green":
            tgt = (14, 17)
        elif zone == "yellow":
            tgt = (10, 13)
        elif zone == "red":
            tgt = (0, 9)
        else:
            tgt = None
        tgt_trimp = tuple(-k * math.log(1 - min(x, 20.999) / 21) for x in tgt) if tgt and k else None

        # ---- safety / anomaly (section 10) ----
        alerts = []
        if cr is not None and nr >= 7:
            run = 0
            for j in range(i, max(-1, i - 3), -1):
                if rhr[j] is not None and rhr[j] >= cr + 7:
                    run += 1
                else:
                    break
            if run >= 3:
                alerts.append("rhr+7x3d")
        if rhr[i] is not None and rhr[i] > 100:
            alerts.append("rhr>100")
        if d.spo2_mean is not None and d.spo2_mean < 92:
            alerts.append("spo2<92")
        ct, st_, nt = _baseline(temp, i)
        if temp[i] is not None and ct is not None and nt >= 7 and temp[i] >= ct + 0.5 and z_p is not None and z_p >= 1.0:
            alerts.append("temp+resp")                                   # INTERPRETATION of 明显偏高
        level = "red" if alerts else ("green" if nr >= 7 else None)
        last7 = [days[j].tst_min for j in range(max(0, i - 6), i + 1) if days[j].tst_min]
        sleep_warn = bool(last7) and sum(last7) / len(last7) < 360

        # ---- trend: 3 consecutive days same direction, |z|>=0.5 ----
        zs = []
        for j in range(max(0, i - 2), i + 1):
            c2, s2, n2 = _baseline(hrv, j)
            zs.append(_z(hrv[j], c2, s2, n2))
        trend = "stable"
        if len(zs) == 3 and all(z is not None and z <= -0.5 for z in zs):
            trend = "hrv_down_trend"
        elif len(zs) == 3 and all(z is not None and z >= 0.5 for z in zs):
            trend = "hrv_up_trend"

        r.update({
            "z": {"hrv": z_h, "rhr": z_r, "resp": z_p, "sleep_perf": z_s},
            "recovery": {"score": rec[i], "zone": zone, "status": status, "composite_z": zc},
            "sleep": {"performance": perf[i], "components": comps, "need_min": need, "base_need_min": base_need,
                      "debt7_min": debt7},
            "load": {"trimp": t, "display21": load21[i], "k": k, "sessions": sess_out},
            "target": {"display21_range": tgt, "trimp_range": tgt_trimp},
            "anomaly": {"level": level, "alerts": alerts, "sleep_warning": sleep_warn},
            "fatigue": {"state": trend},
        })
        out.append(r)
    return out
