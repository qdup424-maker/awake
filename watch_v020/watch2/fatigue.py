"""Fatigue-trend classification from 7-day HRV vs normal range, 7-day RHR and load.

Rules follow the HRV-monitoring interpretation literature (Plews 2012/2013;
Buchheit 2014; Le Meur 2013): a *sustained* (>=3 days) drop of the 7-day lnHRV
mean below the normal range together with high relative load suggests
accumulating training fatigue; the same drop with low load points to
non-training stress (sleep, illness, life stress). A rise above the range with
lower RHR is usually positive adaptation, but with very high load can reflect
parasympathetic saturation -> labelled "watch".
"""
from __future__ import annotations

from typing import Sequence


def classify(band_hist: Sequence[str | None], rhr7_z: float | None, acwr: float | None,
             anomaly_level: str | None) -> tuple[str, list[str]]:
    if not band_hist or band_hist[-1] is None:
        return "insufficient_data", []
    last3 = list(band_hist[-3:])
    below3 = len(last3) == 3 and all(b == "below" for b in last3)
    above3 = len(last3) == 3 and all(b == "above" for b in last3)
    why = [f"hrv7={band_hist[-1]}"]
    if rhr7_z is not None:
        why.append(f"rhr7_z={rhr7_z:+.1f}")
    if acwr is not None:
        why.append(f"acwr={acwr:.2f}")
    if anomaly_level == "red":
        return "possible_illness", why
    if below3:
        if acwr is not None and acwr >= 1.15:
            return "fatigue_accumulating", why
        return "non_training_stress", why
    if above3:
        if acwr is not None and acwr >= 1.3:
            return "saturation_watch", why
        if rhr7_z is not None and rhr7_z <= 0:
            return "positive_adaptation", why
    return "stable", why
