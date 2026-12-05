"""Sleep metrics v0.2: need, debt, Sleep Regularity Index, sleep score.

* SRI (Phillips et al. 2017): probability of being in the same sleep/wake state
  at two time points 24 h apart, scaled to -100..100. Implementation follows
  the definition used in pyActigraphy (GPL-3; read for reference, rewritten
  here independently) but only compares consecutive day pairs where BOTH days
  were observed (watch worn), so missing nights do not count as "awake".
* Debt: exponentially-forgetting balance where surplus sleep repays debt
  (v0.1 ignored surplus and used a hard 7-day window, which makes debt jump
  when a bad night leaves the window). Unknown nights add nothing.
  Rationale: deficits accumulate (Van Dongen 2003) and repayment takes several
  nights (Kitamura 2016); the exact time-constant is a configurable heuristic.
* Sleep score is a descriptive composite. It is NOT a validated clinical scale;
  its usefulness is tested against the user's own next-day ratings.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from typing import Sequence
from zoneinfo import ZoneInfo

import numpy as np

from .config import SleepParams


def sleep_state_grid(intervals: Sequence[tuple[datetime, datetime]], day: date, tz: ZoneInfo) -> np.ndarray:
    """1-min boolean asleep grid for the noon(day-1) -> noon(day) window."""
    start = datetime.combine(day - timedelta(days=1), time(12, 0), tz)
    grid = np.zeros(1440, dtype=bool)
    for a, b in intervals:
        i0 = int(math.floor((a - start).total_seconds() / 60.0))
        i1 = int(math.ceil((b - start).total_seconds() / 60.0))
        i0, i1 = max(0, i0), min(1440, i1)
        if i1 > i0:
            grid[i0:i1] = True
    return grid


def sri(grids: Sequence[np.ndarray | None], min_pairs: int) -> float | None:
    """grids[k] = asleep grid for consecutive days, None if not observed."""
    agree, total, pairs = 0, 0, 0
    for g0, g1 in zip(grids[:-1], grids[1:]):
        if g0 is None or g1 is None:
            continue
        agree += int(np.sum(g0 == g1))
        total += g0.size
        pairs += 1
    if pairs < min_pairs or total == 0:
        return None
    return 200.0 * agree / total - 100.0


def update_debt(prev: float, need_min: float, slept_min: float | None, sp: SleepParams) -> float:
    lam = math.exp(-1.0 / sp.debt_tau_days)
    if slept_min is None:
        return prev * lam
    return min(sp.debt_cap_min, max(0.0, prev * lam + (need_min - slept_min)))


def target_tonight(need_min: float, debt_min: float, sp: SleepParams) -> float:
    return need_min + min(sp.need_debt_cap_min, debt_min * sp.need_debt_fraction)


def sleep_score(tst_min: float | None, need_min: float, sri_val: float | None,
                efficiency: float | None, sp: SleepParams) -> tuple[float | None, dict]:
    comps, weights = {}, {}
    if tst_min is not None:
        comps["sufficiency"] = 100.0 * min(1.0, tst_min / need_min)
        weights["sufficiency"] = sp.w_sufficiency
    if sri_val is not None:
        comps["regularity"] = max(0.0, min(100.0, sri_val))
        weights["regularity"] = sp.w_regularity
    if efficiency is not None:
        comps["continuity"] = 100.0 * min(1.0, efficiency / sp.efficiency_ideal)
        weights["continuity"] = sp.w_continuity
    if "sufficiency" not in comps:
        return None, comps
    wsum = sum(weights.values())
    return sum(comps[k] * weights[k] for k in comps) / wsum, comps
