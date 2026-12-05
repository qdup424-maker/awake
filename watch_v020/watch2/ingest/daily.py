"""Assemble one ``DailyInputs`` per local date from cleaned samples.

Attribution conventions (same as v0.1):
* sleep-derived values (nocturnal HRV, sleeping HR, respiration, wrist temp,
  SpO2 during sleep) -> the wake date of the main sleep;
* activity / workouts / steps / Apple RHR -> the calendar date.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .. import models as M
from ..config import Params, UserProfile
from . import dedup, quality, sleep as sleepmod
from .dedup import source_rank


class _Index:
    """Sorted-by-start view of one kind for fast window queries."""

    def __init__(self, samples: list[M.Sample]):
        self.s = sorted(samples, key=lambda x: x.start)
        self.t = [x.start for x in self.s]

    def window(self, a: datetime, b: datetime) -> list[M.Sample]:
        return self.s[bisect_left(self.t, a): bisect_right(self.t, b)]


def _split_by_day(pieces: list[M.Sample], tz: ZoneInfo) -> dict[date, float]:
    out: dict[date, float] = defaultdict(float)
    for p in pieces:
        a, b = p.start.astimezone(tz), p.end.astimezone(tz)
        v = float(p.value)
        if a.date() == b.date() or p.duration_s <= 0:
            out[a.date()] += v
            continue
        cur = a
        while cur < b:
            nxt = min(b, datetime.combine(cur.date() + timedelta(days=1), datetime.min.time(), tz))
            out[cur.date()] += v * (nxt - cur).total_seconds() / p.duration_s
            cur = nxt
    return out


def build_daily(samples: list[M.Sample], workouts: list[M.Workout], profile: UserProfile,
                params: Params, subjective: dict[date, dict] | None = None,
                start: date | None = None, end: date | None = None):
    """Full ingest pipeline: QC -> dedup -> sleep -> per-day assembly.

    Returns (list[DailyInputs], ingest_report).
    """
    tz = ZoneInfo(profile.timezone)
    pr = params.source_priority
    samples, rejected = quality.filter_plausible(samples, params.quality)
    samples, dd_report = dedup.dedup_all(samples, pr, tz)
    by_kind = defaultdict(list)
    for s in samples:
        by_kind[s.kind].append(s)
    sleep_map, sleep_notes = sleepmod.build_sleep(by_kind[M.SLEEP], tz, params.sleep, params.quality, pr)
    idx = {k: _Index(v) for k, v in by_kind.items()}
    empty = _Index([])
    steps_day = _split_by_day(by_kind[M.STEPS], tz)

    # de-duplicate workouts recorded by two apps: keep best-ranked when overlapping >50 %
    wk = sorted(workouts, key=lambda w: (source_rank(w.source, w.device, pr), w.start))
    kept_w: list[M.Workout] = []
    for w in wk:
        dup = False
        for k in kept_w:
            ov = (min(w.end, k.end) - max(w.start, k.start)).total_seconds()
            if ov > 0.5 * min(w.minutes, k.minutes) * 60:
                dup = True
                break
        if not dup:
            kept_w.append(w)
    w_by_day = defaultdict(list)
    for w in kept_w:
        w_by_day[w.start.astimezone(tz).date()].append(w)

    worn_days = set()
    for s in by_kind[M.HR]:
        if source_rank(s.source, s.device, pr) < 1:
            worn_days.add(s.start.astimezone(tz).date())

    all_days = set(sleep_map) | set(w_by_day) | set(steps_day) | worn_days
    for s in by_kind[M.RHR]:
        all_days.add(s.start.astimezone(tz).date())
    if not all_days:
        return [], {"rejected": rejected, "dedup": dd_report, "sleep": sleep_notes}
    d0 = start or min(all_days)
    d1 = end or max(all_days)
    subjective = subjective or {}
    rhr_by_day = defaultdict(list)
    for s in by_kind[M.RHR]:
        rhr_by_day[s.start.astimezone(tz).date()].append(float(s.value))
    vo2_by_day = defaultdict(list)
    for s in by_kind[M.VO2]:
        vo2_by_day[s.start.astimezone(tz).date()].append(float(s.value))

    out = []
    d = d0
    while d <= d1:
        di = M.DailyInputs(day=d)
        main, naps = sleep_map.get(d, (None, []))
        di.main_sleep = main
        di.naps_min = sum(n.asleep_min for n in naps)
        for sess in ([main] if main else []) + naps:
            di.all_asleep_intervals.extend(sess.asleep_intervals)
        if main is not None:
            hrv = [float(s.value) for s in idx.get(M.HRV, empty).window(main.start, main.end)]
            hrv = [h for h in hrv if h > 0]
            if hrv:
                di.hrv_n = len(hrv)
                di.hrv_ln_night = sum(math.log(h) for h in hrv) / len(hrv)
                di.hrv_sdnn_mean = sum(hrv) / len(hrv)
                if len(hrv) >= 2:
                    lns = [math.log(h) for h in hrv]
                    mu = di.hrv_ln_night
                    di.hrv_ln_var = sum((x - mu) ** 2 for x in lns) / (len(lns) - 1)
            hrs = []
            for a, b in main.asleep_intervals:
                hrs.extend(float(s.value) for s in idx.get(M.HR, empty).window(a, b))
            if hrs:
                di.sleep_hr_samples = hrs
                srt = sorted(hrs)
                m = len(srt) // 2
                di.sleep_hr_median = srt[m] if len(srt) % 2 else (srt[m - 1] + srt[m]) / 2
            rr = [float(s.value) for s in idx.get(M.RESP, empty).window(main.start, main.end)]
            if rr:
                di.resp = sum(rr) / len(rr)
            ox = [float(s.value) for s in idx.get(M.SPO2, empty).window(main.start, main.end)]
            if ox:
                di.spo2_mean, di.spo2_min = sum(ox) / len(ox), min(ox)
            tw = [float(s.value) for s in idx.get(M.TEMP, empty).window(
                main.start - timedelta(hours=2), main.end + timedelta(hours=2))]
            if tw:
                di.wrist_temp = sum(tw) / len(tw)
        if rhr_by_day.get(d):
            di.rhr = sum(rhr_by_day[d]) / len(rhr_by_day[d])
        if vo2_by_day.get(d):
            di.vo2max = vo2_by_day[d][-1]
        for w in sorted(w_by_day.get(d, []), key=lambda w: w.start):
            hr = [(s.start, float(s.value)) for s in idx.get(M.HR, empty).window(w.start, w.end)]
            rpe, rpe_est = w.rpe, None
            eff = idx.get(M.EFFORT, empty).window(w.start - timedelta(minutes=5), w.end + timedelta(hours=3))
            est = idx.get(M.EFFORT_EST, empty).window(w.start - timedelta(minutes=5), w.end + timedelta(hours=3))
            if rpe is None and eff:
                rpe = float(eff[0].value)
            if est:
                rpe_est = float(est[0].value)
            di.workouts.append(M.Workout(w.start, w.end, w.activity, w.source, w.device, rpe, rpe_est))
            di.workout_hr.append(hr)
        di.steps = steps_day.get(d)
        di.worn = d in worn_days or main is not None
        if d in subjective:
            di.subjective = dict(subjective[d])
            if "rpe" in subjective[d] and di.workouts and di.workouts[-1].rpe is None:
                w = di.workouts[-1]
                di.workouts[-1] = M.Workout(w.start, w.end, w.activity, w.source, w.device,
                                            float(subjective[d]["rpe"]), w.rpe_estimated)
        out.append(di)
        d += timedelta(days=1)
    report = {"rejected": rejected, "dedup": dd_report, "sleep": sleep_notes,
              "workouts_in": len(workouts), "workouts_kept": len(kept_w)}
    return out, report
