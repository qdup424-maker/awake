"""Sleep sessionisation.

* Segments are processed per source; a night is never assembled from two
  sources (Watch stages + a third-party app would double count).
* Asleep segments (core/deep/rem/unspecified) are unioned, then merged into a
  session when the gap is < ``merge_gap_min`` (v0.1 rule: 3 h).
* A session belongs to the local date on which it ENDS (wake date) -> a night
  crossing midnight is never split in two (v0.1 rule, kept).
* Sessions from all sources compete: best-ranked source first, staged before
  unstaged, longer before shorter; a session overlapping an accepted one is
  discarded (duplicate night from another app).
* Main sleep = longest session of the wake date that is >= 3 h asleep or whose
  midpoint lies outside 11:00-19:00 local; everything else is a nap.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .. import models as M
from ..config import QualityParams, SleepParams
from .dedup import source_rank


def union_intervals(iv: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    out: list[list[datetime]] = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _minutes(iv) -> float:
    return sum((b - a).total_seconds() for a, b in iv) / 60.0


def _clip_minutes(segs, lo, hi) -> float:
    tot = 0.0
    for a, b in segs:
        a2, b2 = max(a, lo), min(b, hi)
        if b2 > a2:
            tot += (b2 - a2).total_seconds()
    return tot / 60.0


def sessions_for_source(segs: list[M.Sample], sp: SleepParams) -> list[M.SleepSession]:
    asleep = union_intervals([(s.start, s.end) for s in segs if s.value in M.ASLEEP_STAGES])
    if not asleep:
        return []
    groups: list[list[tuple[datetime, datetime]]] = [[asleep[0]]]
    for iv in asleep[1:]:
        gap = (iv[0] - groups[-1][-1][1]).total_seconds() / 60.0
        if gap < sp.merge_gap_min:
            groups[-1].append(iv)
        else:
            groups.append([iv])
    out = []
    src = segs[0].source
    for g in groups:
        st, en = g[0][0], g[-1][1]
        stages = {}
        for stg in ("core", "deep", "rem", "unspecified"):
            stages[stg] = _clip_minutes([(s.start, s.end) for s in segs if s.value == stg], st, en)
        awake = _clip_minutes(union_intervals([(s.start, s.end) for s in segs if s.value == "awake"]), st, en)
        has_stages = (stages["core"] + stages["deep"] + stages["rem"]) > 0
        out.append(M.SleepSession(st, en, _minutes(g), awake, stages, g, src, has_stages))
    return out


def _overlaps(a: M.SleepSession, b: M.SleepSession) -> bool:
    return a.start < b.end and b.start < a.end


def build_sleep(sleep_samples: list[M.Sample], tz: ZoneInfo, sp: SleepParams,
                q: QualityParams, priority: tuple[str, ...]):
    """Return {wake_date: (main_session|None, [naps]), ...} and QC notes."""
    by_src = defaultdict(list)
    for s in sleep_samples:
        by_src[(s.source, s.device)].append(s)
    cands = []
    for (src, dev), segs in by_src.items():
        segs.sort()
        r = source_rank(src, dev, priority)
        for sess in sessions_for_source(segs, sp):
            cands.append((r, not sess.has_stages, -sess.asleep_min, sess.start, sess))
    cands.sort(key=lambda t: t[:4])
    accepted: list[M.SleepSession] = []
    notes = {"duplicate_sessions_dropped": 0, "too_long_dropped": 0}
    for *_, sess in cands:
        if sess.span_min > q.sleep_session_max_h * 60:
            notes["too_long_dropped"] += 1
            continue
        if any(_overlaps(sess, a) for a in accepted):
            notes["duplicate_sessions_dropped"] += 1
            continue
        accepted.append(sess)
    by_day: dict[date, list[M.SleepSession]] = defaultdict(list)
    for sess in accepted:
        by_day[sess.end.astimezone(tz).date()].append(sess)
    result = {}
    for d, sess_list in by_day.items():
        sess_list.sort(key=lambda s: -s.asleep_min)
        main = None
        for s in sess_list:
            mid = (s.start + (s.end - s.start) / 2).astimezone(tz)
            mid_h = mid.hour + mid.minute / 60
            if s.asleep_min >= 180 or not (11.0 <= mid_h < 19.0):
                main = s
                break
        naps = [s for s in sess_list if s is not main and s.asleep_min >= sp.nap_min_duration]
        result[d] = (main, naps)
    return result, notes
