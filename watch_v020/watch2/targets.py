"""Dynamic daily training target (HRV-guided, load-ramp constrained).

Evidence: HRV-guided training (Kiviniemi 2007; Vesterinen 2016; Javaloyes 2019;
meta-analysis Düking 2021) — train hard when the 7-day lnHRV is inside the
normal range, reduce intensity when below — produced equal or slightly better
adaptations than fixed plans with fewer non-responders. Ramp cap ATL/CTL <= 1.3
is a conservative heuristic (not an injury predictor).

Output range is in TRIMP units of the person's own typical session, plus the
v0.1 0-21 display mapping for familiarity.
"""
from __future__ import annotations

from .config import LoadParams, RecoveryParams
from .load import acwr_cap


def daily_target(recovery: float | None, rec_status: str, band: str | None, band_prev: str | None,
                 anomaly: str | None, plan_today: str | None, typical_session: float | None,
                 atl: float, ctl: float, ctl_days: int, lp: LoadParams, rp: RecoveryParams) -> dict:
    reasons = []
    if anomaly == "red":
        mode, f = "rest", (0.0, 0.3)
        reasons.append("anomaly red: physiological alert")
    elif band == "below" and band_prev == "below":
        mode, f = "easy", (0.0, 0.5)
        reasons.append("7-day HRV below normal range for 2+ days (HRV-guided rule)")
    elif recovery is not None and rec_status != "none" and recovery < rp.red:
        mode, f = "easy", (0.0, 0.5)
        reasons.append("recovery red")
    elif recovery is not None and rec_status != "none" and recovery >= rp.green and band in ("within", "above", None):
        mode, f = "hard_ok", (0.9, 1.3)
        reasons.append("recovery green & HRV in/above range")
    elif recovery is not None and rec_status != "none":
        mode, f = "moderate", (0.6, 1.0)
        reasons.append("recovery yellow")
    else:
        mode, f = "follow_plan", (0.6, 1.0)
        reasons.append("no score yet: follow plan at usual volume")
    if plan_today in ("rest", "walk") and mode in ("hard_ok", "moderate", "follow_plan"):
        mode, f = "plan_" + plan_today, (0.0, 0.4)
        reasons.append(f"plan says {plan_today}")
    out = {"mode": mode, "factor": f, "reasons": reasons, "trimp_range": None, "ramp_cap": None}
    if typical_session:
        lo, hi = f[0] * typical_session, f[1] * typical_session
        if ctl_days >= lp.ctl_min_days and ctl > 0:
            cap = acwr_cap(atl, ctl, lp)
            out["ramp_cap"] = cap
            if cap is not None and hi > cap:
                hi = max(lo, cap)
                reasons.append(f"ramp cap ATL/CTL<={lp.acwr_ramp_cap}")
                if cap < lo:
                    lo = cap
        out["trimp_range"] = (lo, hi)
    return out
