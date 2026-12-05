"""Small, dependency-free statistics used everywhere (deterministic)."""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

MAD_K = 1.4826  # MAD -> SD for normal data


def clean(xs: Iterable[float | None]) -> list[float]:
    return [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]


def mean(xs: Sequence[float]) -> float | None:
    xs = clean(xs)
    return sum(xs) / len(xs) if xs else None


def median(xs: Sequence[float]) -> float | None:
    xs = sorted(clean(xs))
    n = len(xs)
    if n == 0:
        return None
    m = n // 2
    return xs[m] if n % 2 else (xs[m - 1] + xs[m]) / 2.0


def sd(xs: Sequence[float], ddof: int = 1) -> float | None:
    xs = clean(xs)
    if len(xs) <= ddof:
        return None
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - ddof))


def mad(xs: Sequence[float]) -> float | None:
    med = median(xs)
    if med is None:
        return None
    return median([abs(x - med) for x in clean(xs)])


def robust_center_scale(xs: Sequence[float], floor: float = 0.0) -> tuple[float | None, float | None]:
    """Median and 1.4826*MAD; falls back to SD when MAD collapses (many ties)."""
    xs = clean(xs)
    if not xs:
        return None, None
    c = median(xs)
    s = MAD_K * mad(xs)
    if s == 0 or s is None:
        s = sd(xs) or 0.0
    return c, max(s, floor)


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def rank(xs: Sequence[float]) -> list[float]:
    """Average ranks (ties get mean rank), 1-based."""
    idx = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and xs[idx[j + 1]] == xs[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[idx[k]] = avg
        i = j + 1
    return r


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 3 or n != len(y):
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def paired(x: Sequence, y: Sequence) -> tuple[list[float], list[float]]:
    px, py = [], []
    for a, b in zip(x, y):
        if a is None or b is None:
            continue
        if isinstance(a, float) and math.isnan(a) or isinstance(b, float) and math.isnan(b):
            continue
        px.append(float(a)); py.append(float(b))
    return px, py


def spearman(x: Sequence, y: Sequence) -> float | None:
    px, py = paired(x, y)
    if len(px) < 3:
        return None
    return pearson(rank(px), rank(py))


def auc(scores: Sequence, labels: Sequence) -> float | None:
    """ROC AUC = P(score_pos > score_neg) (Mann-Whitney), ties count 0.5."""
    s, l = paired(scores, labels)
    pos = [a for a, b in zip(s, l) if b >= 0.5]
    neg = [a for a, b in zip(s, l) if b < 0.5]
    if not pos or not neg:
        return None
    r = rank(pos + neg)
    rp = sum(r[: len(pos)])
    return (rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def bootstrap_ci(fn, data: list, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of fn(resampled data). Deterministic given seed."""
    rng = random.Random(seed)
    vals = []
    n = len(data)
    if n < 3:
        return None, None
    for _ in range(n_boot):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        v = fn(sample)
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return None, None
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return lo, hi


def block_bootstrap_ci(fn, data: list, block: int = 7, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Moving-block bootstrap for autocorrelated daily series."""
    rng = random.Random(seed)
    n = len(data)
    if n < max(3, block):
        return None, None
    vals = []
    nb = math.ceil(n / block)
    for _ in range(n_boot):
        sample = []
        for _ in range(nb):
            st = rng.randrange(0, n - block + 1)
            sample.extend(data[st: st + block])
        v = fn(sample[:n])
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return None, None
    vals.sort()
    return vals[int(alpha / 2 * len(vals))], vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]


def theil_sen_slope(y: Sequence[float | None]) -> float | None:
    """Median of pairwise slopes, x = index (days). Robust trend estimate."""
    pts = [(i, v) for i, v in enumerate(y) if v is not None]
    if len(pts) < 4:
        return None
    slopes = [(b[1] - a[1]) / (b[0] - a[0]) for k, a in enumerate(pts) for b in pts[k + 1:]]
    return median(slopes)
