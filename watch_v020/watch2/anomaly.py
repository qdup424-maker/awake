"""Multi-signal physiological anomaly detection (not a diagnosis).

Lineage:
* Mishra et al. 2020 (Nat Biomed Eng) / Stanford AnomalyDetect (MIT): elevated
  resting HR vs a ~1-month personal baseline precedes symptom onset in many
  infections. Source review: the online script uses an EllipticEnvelope with a
  fixed ``contamination=0.1`` -> ~10 % of hours are flagged by construction, and
  ``seasonal_decompose(freq=1)`` is effectively a no-op. We keep the idea
  (personal baseline, multi-day persistence, graded alerts) but not that model.
* Alavi et al. 2022 (Nat Med, "NightSignal"): nightly RHR + CuSum gave
  real-time alerts with fewer false positives -> one-sided CuSum (Page 1954)
  on the nightly HR z-score.
* Wrist temperature and respiration rate rise in febrile illness (Mason 2022,
  Apple/Oura temperature studies); concordance of >=2 signals increases
  specificity.

Levels: "red" (>=2 concordant signals on 2 consecutive days, or an absolute
safety rule), "yellow" (CuSum alarm, the same signal >=3 SD on 2 consecutive
days, or >=2 signals on one day), "green", or None while baselines are
building (absolute rules still apply).
"""
from __future__ import annotations

from .config import AnomalyParams


def signal_flags(z: dict[str, float | None], temp_delta: float | None, ap: AnomalyParams) -> list[str]:
    out = []
    for k, v in z.items():
        if v is not None and v >= ap.z_single:
            out.append(k)
    if temp_delta is not None and temp_delta >= ap.temp_delta_c and "temp" not in out:
        out.append("temp")
    return out


def cusum_step(prev: float, z: float | None, ap: AnomalyParams) -> float:
    if z is None:
        return prev * 0.5           # decay when unobserved, never add evidence
    return min(2 * ap.cusum_h, max(0.0, prev + z - ap.cusum_k))


def level(flags: list[str], prev_flags: list[str], z: dict, cusum: float, absolute: list[str],
          baselines_ready: bool, ap: AnomalyParams, prev_z: dict | None = None) -> tuple[str | None, list[str]]:
    reasons = list(absolute)
    if absolute:
        return "red", reasons
    if not baselines_ready:
        return None, ["baseline_building"]
    if len(flags) >= 2 and len(prev_flags) >= 2:
        return "red", [f"{len(flags)} signals 2 days: {','.join(flags)}"]
    prev_z = prev_z or {}
    # a single strong deviation must persist 2 days (one-day artefacts are common)
    strong = [k for k, v in z.items() if v is not None and v >= ap.z_strong
              and prev_z.get(k) is not None and prev_z[k] >= ap.z_strong]
    if cusum >= ap.cusum_h:
        reasons.append(f"cusum={cusum:.1f}")
    if strong:
        reasons.append("strong:" + ",".join(strong))
    if len(flags) >= 2:
        reasons.append("signals:" + ",".join(flags))
    if reasons:
        return "yellow", reasons
    return "green", []
