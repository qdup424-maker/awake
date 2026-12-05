"""Walk-forward backtest: v0.1 reference vs v0.2 on simulated persons with ground truth.

Protocol (see docs/VALIDATION_PROTOCOL.md):
* DEV set   : seeds 1..N_dev, regime "dev"  -> used while developing v0.2.
* HOLDOUT   : seeds 1001.., regime "holdout" (wider parameter ranges), run
              ONCE after v0.2 parameters were frozen (params_hash recorded).
* Every metric is computed per person; v0.2 - v0.1 differences are summarised
  across persons with a bootstrap CI. A difference is called an improvement
  only if the 95 % CI excludes 0.
* Both versions see the identical ingested DailyInputs; comparisons of
  recovery use only days on which BOTH produced a score.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import timedelta

from .config import Params, UserProfile
from .engine import run_v02
from .ingest.daily import build_daily
from .legacy_v010 import run_v01
from .sim.simulator import SimConfig, simulate
from .stats import auc, bootstrap_ci, mean, spearman


def _first(xs, pred):
    for i, x in enumerate(xs):
        if pred(x):
            return i
    return None


def evaluate_person(cfg: SimConfig, params: Params | None = None, profile: UserProfile | None = None,
                    contaminate_off: bool = False) -> dict:
    params = params or Params()
    sim = simulate(cfg)
    prof = profile or UserProfile(timezone=cfg.tz, age=None, sleep_need_min=480.0)
    days, rep = build_daily(sim.samples, sim.workouts, prof, params, sim.subjective)
    # align truth by date
    tmap = {t["date"]: t for t in sim.truth}
    truth = [tmap.get(d.day) for d in days]
    v1 = run_v01(days, prof, params)
    v2 = run_v02(days, prof, params)
    return metrics(days, truth, v1, v2) | {"seed": cfg.seed, "regime": cfg.regime}


def metrics(days, truth, v1, v2) -> dict:
    m: dict = {}
    n = len(days)
    # ---------- recovery ----------
    both = [i for i in range(n) if truth[i] and v1[i]["recovery"]["zone"] is not None
            and v2[i]["recovery"]["status"] != "none"]
    for tag, res in (("v1", v1), ("v2", v2)):
        sc = [res[i]["recovery"]["score"] for i in both]
        rd = [truth[i]["readiness"] for i in both]
        en = [truth[i]["energy"] for i in both]
        m[f"{tag}_rec_rho_readiness"] = spearman(sc, rd)
        m[f"{tag}_rec_rho_energy"] = spearman(sc, en)
        m[f"{tag}_rec_auc_lowenergy"] = auc([-s for s in sc], [1.0 if e <= 2 else 0.0 for e in en])
        zones = [res[i]["recovery"]["zone"] for i in both]
        for z in ("red", "yellow", "green"):
            m[f"{tag}_zone_{z}"] = zones.count(z) / len(zones) if zones else None
        # red-zone precision for "bad day" = readiness in person's lowest tertile
        rd_sorted = sorted(rd)
        if rd_sorted:
            t1 = rd_sorted[len(rd_sorted) // 3]
            reds = [k for k, z in enumerate(zones) if z == "red"]
            m[f"{tag}_red_precision"] = (sum(1 for k in reds if rd[k] <= t1) / len(reds)) if reds else None
        # day-to-day volatility not explained by truth
        m[f"{tag}_rec_volatility"] = mean([abs(sc[k] - sc[k - 1]) for k in range(1, len(sc))]) if len(sc) > 2 else None
    m["rec_days_compared"] = len(both)
    m["v1_rec_coverage"] = sum(1 for r in v1 if r["recovery"]["zone"] is not None) / n
    m["v2_rec_coverage"] = sum(1 for r in v2 if r["recovery"]["status"] != "none") / n
    # ---------- sleep debt ----------
    idx = [i for i in range(n) if truth[i]]
    m["v1_debt_rho"] = spearman([v1[i]["sleep"]["debt7_min"] for i in idx], [truth[i]["deficit_h"] for i in idx])
    m["v2_debt_rho"] = spearman([v2[i]["sleep"]["debt_min"] for i in idx], [truth[i]["deficit_h"] for i in idx])
    m["v1_sleepscore_rho_energy"] = spearman([v1[i]["sleep"]["performance"] for i in idx], [truth[i]["energy"] for i in idx])
    m["v2_sleepscore_rho_energy"] = spearman([v2[i]["sleep"]["score"] for i in idx], [truth[i]["energy"] for i in idx])
    m["v1_regularity_mean"] = mean([v1[i]["sleep"]["components"].get("regularity") for i in idx])
    m["v2_sri_mean"] = mean([v2[i]["sleep"]["sri"] for i in idx])
    m["irregularity_min"] = truth[idx[0]]["irregularity_min"] if idx else None
    # ---------- load ----------
    tr = [i for i in idx if truth[i]["load_true"] > 0]
    m["v1_load_rho"] = spearman([v1[i]["load"]["trimp"] for i in tr], [truth[i]["load_true"] for i in tr])
    m["v2_load_rho"] = spearman([v2[i]["load"]["day_load"] for i in tr], [truth[i]["load_true"] for i in tr])
    # ---------- fatigue (overload blocks) ----------
    hi_fat = sorted(truth[i]["fatigue"] for i in idx)
    thr = hi_fat[int(0.85 * len(hi_fat))] if hi_fat else 0
    lab = [1.0 if truth[i]["fatigue"] >= thr else 0.0 for i in idx]
    p1 = [1.0 if v1[i]["fatigue"]["state"] == "hrv_down_trend" else 0.0 for i in idx]
    p2 = [1.0 if v2[i]["fatigue"]["state"] == "fatigue_accumulating" else 0.0 for i in idx]
    for tag, p in (("v1", p1), ("v2", p2)):
        tp = sum(1 for a, b in zip(p, lab) if a and b); fp = sum(1 for a, b in zip(p, lab) if a and not b)
        pos = sum(lab); neg = len(lab) - pos
        m[f"{tag}_fatigue_sens"] = tp / pos if pos else None
        m[f"{tag}_fatigue_fpr"] = fp / neg if neg else None
    # ---------- anomaly / illness ----------
    episodes = []
    i = 0
    while i < n:
        if truth[i] and truth[i]["ill"]:
            j = i
            while j + 1 < n and truth[j + 1] and truth[j + 1]["ill"]:
                j += 1
            episodes.append((i, j))
            i = j + 1
        else:
            i += 1
    for tag, res, levels in (("v1", v1, ("red",)), ("v2red", v2, ("red",)), ("v2any", v2, ("red", "yellow"))):
        alert = [res[k]["anomaly"]["level"] in levels for k in range(n)]
        det, leads = 0, []
        scored_eps = 0
        covered = set()
        for a, b in episodes:
            if a < 30:
                continue
            scored_eps += 1
            win = range(max(0, a - 3), min(n, b + 1))
            hits = [k for k in win if alert[k]]
            if hits:
                det += 1
                leads.append(hits[0] - a)
            covered.update(range(max(0, a - 4), min(n, b + 4)))
        fa_days = sum(1 for k in range(30, n) if alert[k] and k not in covered and not (truth[k] and truth[k]["ill_any"]))
        quiet = sum(1 for k in range(30, n) if k not in covered)
        m[f"{tag}_ill_sens"] = det / scored_eps if scored_eps else None
        m[f"{tag}_ill_delay"] = mean(leads) if leads else None
        m[f"{tag}_false_alert_per30d"] = 30.0 * fa_days / quiet if quiet else None
    m["episodes"] = sum(1 for a, _ in episodes if a >= 30)
    return m


PAIRS = [
    ("rec_rho_readiness", "higher"), ("rec_rho_energy", "higher"), ("rec_auc_lowenergy", "higher"),
    ("red_precision", "higher"), ("rec_volatility", "info"),
    ("debt_rho", "higher"), ("sleepscore_rho_energy", "higher"), ("load_rho", "higher"),
    ("fatigue_sens", "higher"), ("fatigue_fpr", "lower"),
]


def summarise(rows: list[dict], n_boot: int = 2000) -> dict:
    out = {}
    for key, better in PAIRS:
        d = [(r[f"v2_{key}"], r[f"v1_{key}"]) for r in rows
             if r.get(f"v2_{key}") is not None and r.get(f"v1_{key}") is not None]
        if not d:
            continue
        diffs = [a - b for a, b in d]
        lo, hi = bootstrap_ci(lambda s: sum(s) / len(s), diffs, n_boot=n_boot, seed=42)
        verdict = "n/a"
        if lo is not None and better != "info":
            sign = 1 if better == "higher" else -1
            if sign * lo > 0 or sign * hi > 0 and sign * lo > 0:
                verdict = "v0.2 better"
            elif (sign * hi) < 0:
                verdict = "v0.1 better"
            else:
                verdict = "no significant difference"
            if better == "lower":
                verdict = ("v0.2 better" if hi < 0 else "v0.1 better" if lo > 0 else "no significant difference")
            else:
                verdict = ("v0.2 better" if lo > 0 else "v0.1 better" if hi < 0 else "no significant difference")
        out[key] = {"v1_mean": mean([b for _, b in d]), "v2_mean": mean([a for a, _ in d]),
                    "diff_mean": mean(diffs), "ci95": (lo, hi), "n_persons": len(d),
                    "v2_wins": sum(1 for x in diffs if (x > 0 if better != "lower" else x < 0)), "verdict": verdict}
    for tag in ("v1", "v2red", "v2any"):
        out[f"illness_{tag}"] = {
            "sensitivity": mean([r[f"{tag}_ill_sens"] for r in rows if r.get(f"{tag}_ill_sens") is not None]),
            "delay_days_vs_onset": mean([r[f"{tag}_ill_delay"] for r in rows if r.get(f"{tag}_ill_delay") is not None]),
            "false_alerts_per_30d": mean([r[f"{tag}_false_alert_per30d"] for r in rows if r.get(f"{tag}_false_alert_per30d") is not None]),
        }
    for tag in ("v1", "v2"):
        out[f"zones_{tag}"] = {z: mean([r[f"{tag}_zone_{z}"] for r in rows if r.get(f"{tag}_zone_{z}") is not None])
                              for z in ("red", "yellow", "green")}
        out[f"coverage_{tag}"] = mean([r[f"{tag}_rec_coverage"] for r in rows])
    irr = [r["irregularity_min"] for r in rows]
    out["regularity_vs_true_irregularity"] = {
        "v1_rho": spearman([r["v1_regularity_mean"] for r in rows], irr),
        "v2_rho": spearman([r["v2_sri_mean"] for r in rows], irr),
        "note": "person-level; more negative = metric tracks true schedule irregularity better",
    }
    out["episodes_total"] = sum(r["episodes"] for r in rows)
    return out


def run_set(regime: str, seeds, params: Params | None = None, days: int = 240) -> tuple[list[dict], dict]:
    rows = [evaluate_person(SimConfig(seed=s, regime=regime, days=days), params) for s in seeds]
    return rows, summarise(rows)
