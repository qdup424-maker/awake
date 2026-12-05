"""Personal long-term baseline (strictly prior days -> no look-ahead leakage).

Baseline for day i uses values from days [i-window, i-1] only. Robust centre
(median) and scale (1.4826*MAD, SD fallback, floored). Status:
  n < min_n_provisional -> "none" (describe only, no score)
  n < min_n_formal      -> "provisional"
  otherwise             -> "ok"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .stats import robust_center_scale


@dataclass(frozen=True)
class Baseline:
    center: float | None
    scale: float | None
    n: int
    status: str

    def z(self, x: float | None) -> float | None:
        if x is None or self.center is None or not self.scale or self.status == "none":
            return None
        return (x - self.center) / self.scale


def baseline_at(series: Sequence[float | None], i: int, window: int, floor: float,
                min_prov: int, min_formal: int) -> Baseline:
    lo = max(0, i - window)
    vals = [v for v in series[lo:i] if v is not None]
    n = len(vals)
    if n == 0:
        return Baseline(None, None, 0, "none")
    c, s = robust_center_scale(vals, floor)
    status = "ok" if n >= min_formal else "provisional" if n >= min_prov else "none"
    return Baseline(c, s, n, status)


def rolling_mean(series: Sequence[float | None], i: int, k: int = 7, min_n: int = 3) -> float | None:
    vals = [v for v in series[max(0, i - k + 1): i + 1] if v is not None]
    return sum(vals) / len(vals) if len(vals) >= min_n else None
