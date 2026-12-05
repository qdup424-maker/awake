"""De-duplication across exact copies and overlapping sources.

Rules (each one is unit-tested):
1. Exact duplicates (same kind/start/end/value/source) -> keep one.
2. Cumulative kinds (steps, energy, exercise minutes): for every elementary
   time slice, only the highest-priority source covering it contributes, and a
   sample's value is pro-rated by overlap. This mirrors what the Health app does
   when iPhone and Watch both count steps, so totals are not doubled.
3. Discrete kinds (HR, HRV, RHR, ...): inside each bucket (1 h for HR, a
   noon-to-noon "night-day" for the rest) only the best-ranked source is kept.
   This removes e.g. a third-party app writing HRV every 5 minutes next to the
   Watch's own samples (a common real-world pattern).
Source rank: index of the first ``priority`` substring found in the source name
(e.g. "...Apple Watch" -> 0, "...iPhone" -> 1); anything else (third-party apps,
manual entries) ranks last. Ties broken by source name for determinism.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .. import models as M


def source_rank(source: str, device: str, priority: tuple[str, ...]) -> float:
    s = source.lower()
    for i, p in enumerate(priority):
        if p in s:
            return float(i)
    d = device.lower()
    for i, p in enumerate(priority):
        if p in d:
            return i + 0.5          # third-party app that tags a Watch device
    return float(len(priority))


def drop_exact_duplicates(samples: list[M.Sample]) -> tuple[list[M.Sample], int]:
    seen, out = set(), []
    for s in samples:
        key = (s.kind, s.start, s.end, s.value, s.source)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out, len(samples) - len(out)


def dedup_cumulative(samples: list[M.Sample], priority: tuple[str, ...]) -> list[M.Sample]:
    """Return pro-rated pieces from the best source per elementary slice."""
    if not samples:
        return []
    out: list[M.Sample] = []
    inst = [s for s in samples if s.duration_s <= 0]
    timed = [s for s in samples if s.duration_s > 0]
    # instantaneous samples: keep best-ranked per exact timestamp
    by_t = defaultdict(list)
    for s in inst:
        by_t[s.start].append(s)
    for t, group in by_t.items():
        best = min(group, key=lambda s: (source_rank(s.source, s.device, priority), s.source))
        out.extend(g for g in group if g.source == best.source)
    if timed:
        bounds = sorted({s.start for s in timed} | {s.end for s in timed})
        timed.sort(key=lambda s: s.start)
        active: list[M.Sample] = []
        j = 0
        for a, b in zip(bounds[:-1], bounds[1:]):
            while j < len(timed) and timed[j].start <= a:
                active.append(timed[j]); j += 1
            active = [s for s in active if s.end > a]
            cover = [s for s in active if s.start <= a and s.end >= b]
            if not cover:
                continue
            best_key = min((source_rank(s.source, s.device, priority), s.source) for s in cover)
            for s in cover:
                if (source_rank(s.source, s.device, priority), s.source) == best_key:
                    frac = (b - a).total_seconds() / s.duration_s
                    out.append(M.Sample(a, b, s.kind, float(s.value) * frac, s.source, s.device, s.unit))
    out.sort()
    return out


def _bucket(s: M.Sample, tz: ZoneInfo) -> tuple:
    loc = s.start.astimezone(tz)
    if s.kind == M.HR:
        return (s.kind, loc.date(), loc.hour)
    return (s.kind, (loc - timedelta(hours=12)).date())


def dedup_discrete(samples: list[M.Sample], priority: tuple[str, ...], tz: ZoneInfo):
    groups = defaultdict(list)
    for s in samples:
        groups[_bucket(s, tz)].append(s)
    kept, report = [], defaultdict(lambda: {"dropped": 0, "buckets_multi_source": 0})
    for key, group in groups.items():
        ranks = {(source_rank(s.source, s.device, priority), s.source) for s in group}
        best = min(ranks)
        if len(ranks) > 1:
            report[key[0]]["buckets_multi_source"] += 1
        for s in group:
            if (source_rank(s.source, s.device, priority), s.source) == best:
                kept.append(s)
            else:
                report[key[0]]["dropped"] += 1
    kept.sort()
    return kept, dict(report)


def dedup_all(samples: list[M.Sample], priority: tuple[str, ...], tz: ZoneInfo):
    """Apply rules 1-3. Sleep samples pass through (handled in sleep.py)."""
    samples, n_exact = drop_exact_duplicates(samples)
    cum = [s for s in samples if s.kind in M.CUMULATIVE_KINDS]
    disc = [s for s in samples if s.kind in M.DISCRETE_KINDS]
    sleep = [s for s in samples if s.kind == M.SLEEP]
    cum_out = []
    by_kind = defaultdict(list)
    for s in cum:
        by_kind[s.kind].append(s)
    for k in sorted(by_kind):
        cum_out.extend(dedup_cumulative(by_kind[k], priority))
    disc_out, rep = dedup_discrete(disc, priority, tz)
    report = {"exact_duplicates_removed": n_exact, "discrete": rep,
              "cumulative_in": len(cum), "cumulative_pieces_out": len(cum_out)}
    return sorted(cum_out + disc_out + sleep), report
