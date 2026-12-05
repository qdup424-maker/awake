"""Synthetic Apple-Watch-like data with KNOWN ground truth.

Purpose: verify implementations end-to-end (parser -> dedup -> metrics) and
compare v0.1 vs v0.2 against a truth that real data never provides.

IMPORTANT LIMITATION: conclusions are conditional on this generative model.
To limit circularity the simulator is *not* written in terms of either scoring
formula: latent readiness comes from a Banister fitness/fatigue model with
person-specific time constants (not the 7/42 d used by the scorer), a
homeostatic sleep-deficit state with asymmetric repayment (not the scorer's
debt formula), illness and life-stress episodes, and AR(1) biological noise.
Sensors see readiness only through noisy, person-specific gains. Every
parameter is drawn per person; holdout persons are drawn from WIDER ranges.

Ground-truth outputs per day: readiness (morning), energy 1-5, illness flag
(symptomatic) and prodrome flag, true homeostatic sleep deficit, latent
fatigue, true internal load, schedule irregularity.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .. import models as M

WATCH_SRC, WATCH_DEV = "Sim的Apple Watch", "<<HKDevice>, name:Apple Watch, model:Watch>"
PHONE_SRC, PHONE_DEV = "Sim的iPhone", "<<HKDevice>, name:iPhone, model:iPhone>"
THIRD_SRC = "HRV-Tracker-App"


@dataclass
class SimConfig:
    seed: int = 0
    days: int = 240
    start: date = date(2026, 1, 1)
    tz: str = "Asia/Shanghai"
    regime: str = "dev"          # "dev" or "holdout" (wider parameter ranges)
    p_missing_night: float = 0.12
    p_third_party_hrv: float = 0.25   # fraction of nights a 3rd-party app also writes HRV
    p_iphone_steps: float = 1.0
    p_rpe_logged: float = 0.6
    p_artifact: float = 0.02
    illness_rate: float = 1 / 90      # episodes per day
    stress_rate: float = 1 / 60
    overload_blocks: int = 2


@dataclass
class Person:
    ln_hrv_mu: float
    rhr_mu: float
    resp_mu: float
    temp_mu: float
    a_hrv: float          # ln units per readiness unit
    b_rhr: float          # bpm per readiness unit
    hrv_sample_sd: float
    rhr_noise: float
    need_min: float
    bedtime_h: float      # habitual sleep onset (hours after midnight, can be <0)
    irregularity_min: float
    hr_max: float
    tau_fit: float
    tau_fat: float
    k_fit: float
    k_fat: float
    k_sleep: float
    strength_hr_factor: float   # true load / HR-TRIMP for strength
    ar_phi: float
    ar_sd: float


def draw_person(rng: random.Random, regime: str) -> Person:
    w = 1.5 if regime == "holdout" else 1.0      # wider ranges for holdout
    U = lambda lo, hi: rng.uniform((lo + hi) / 2 - w * (hi - lo) / 2, (lo + hi) / 2 + w * (hi - lo) / 2)
    return Person(
        ln_hrv_mu=math.log(U(35, 80)), rhr_mu=U(50, 68), resp_mu=U(12.5, 15.5), temp_mu=U(34.5, 35.8),
        a_hrv=max(0.03, U(0.07, 0.17)), b_rhr=max(0.6, U(1.4, 3.0)),
        hrv_sample_sd=max(0.15, U(0.25, 0.40)), rhr_noise=max(0.6, U(1.0, 2.0)),
        need_min=U(430, 520), bedtime_h=U(-1.0, 2.5), irregularity_min=max(10.0, U(25, 110)),
        hr_max=U(178, 198), tau_fit=U(30, 55), tau_fat=max(3.0, U(5, 10)),
        k_fit=U(0.3, 0.6), k_fat=U(0.9, 1.6), k_sleep=U(0.25, 0.5),
        strength_hr_factor=U(1.4, 2.2), ar_phi=U(0.3, 0.6), ar_sd=U(0.35, 0.6),
    )


@dataclass
class SimResult:
    samples: list[M.Sample]
    workouts: list[M.Workout]
    subjective: dict[date, dict]
    truth: list[dict]
    person: Person
    config: SimConfig


def _dt(d: date, hours: float, tz) -> datetime:
    return datetime.combine(d, time(0, 0), tz) + timedelta(hours=hours)


def simulate(cfg: SimConfig) -> SimResult:
    rng = random.Random(cfg.seed * 7919 + (0 if cfg.regime == "dev" else 104729))
    tz = ZoneInfo(cfg.tz)
    P = draw_person(rng, cfg.regime)
    samples: list[M.Sample] = []
    workouts: list[M.Workout] = []
    subjective: dict[date, dict] = {}
    truth: list[dict] = []

    # ---- episodes ----
    ill = [0.0] * (cfg.days + 3)
    prodrome = [False] * (cfg.days + 3)
    d = 30
    while d < cfg.days:
        if rng.random() < cfg.illness_rate:
            dur, mag = rng.randint(4, 9), rng.uniform(0.6, 1.4)
            for k in range(-2, dur):
                j = d + k
                if 0 <= j < cfg.days:
                    if k < 0:
                        ill[j] = max(ill[j], mag * (0.35 if k == -2 else 0.65))
                        prodrome[j] = True
                    else:
                        ill[j] = max(ill[j], mag * (1.0 if k < dur - 2 else 0.5))
            d += dur + 10
        d += 1
    stress = [0.0] * cfg.days
    for d in range(cfg.days):
        if rng.random() < cfg.stress_rate:
            for k in range(rng.randint(3, 7)):
                if d + k < cfg.days:
                    stress[d + k] = rng.uniform(0.5, 1.0)
    overload = [1.0] * cfg.days
    for _ in range(cfg.overload_blocks):
        s0 = rng.randint(40, max(41, cfg.days - 20))
        for k in range(14):
            if s0 + k < cfg.days:
                overload[s0 + k] = 1.7

    # ---- weekly plan (alternate strength / cardio / easy) ----
    template = rng.choice([
        ["strength", "walk", "strength", "cardio", "strength", "walk", "rest"],
        ["cardio", "strength", "rest", "cardio", "strength", "cardio", "walk"],
        ["strength", "cardio", "walk", "strength", "cardio", "rest", "walk"],
    ])

    fit = fat = 0.0
    a_fit, a_fat = math.exp(-1 / P.tau_fit), math.exp(-1 / P.tau_fat)
    deficit = 0.0            # hours, homeostatic
    ar = 0.0
    lref = 60.0              # reference load unit
    last_sleep_h = P.need_min / 60
    for day in range(cfg.days):
        D = cfg.start + timedelta(days=day)
        # -------- night ending on D --------
        weekend = D.weekday() in (5, 6)
        onset_h = P.bedtime_h + rng.gauss(0, P.irregularity_min / 60) + (0.7 if weekend else 0.0)
        if stress[day] > 0:
            onset_h += rng.uniform(0.3, 1.2) * stress[day]
        dur_h = (P.need_min / 60) + rng.gauss(-0.4, 0.8) + (0.5 if weekend else 0.0)
        if ill[day] > 0.5:
            dur_h += rng.uniform(0.3, 1.5)
        dur_h = min(12.5, max(3.0, dur_h))
        onset = _dt(D, onset_h, tz)
        wake = onset + timedelta(hours=dur_h)
        # wake must be on D (if onset late, fine)
        if wake.astimezone(tz).date() != D:
            shift = datetime.combine(D, time(9, 0), tz) - wake
            onset, wake = onset + shift, wake + shift
        awake_min = max(0.0, rng.gauss(18, 10))
        asleep_h = max(2.5, dur_h - awake_min / 60)
        # homeostatic deficit: accumulate fully, repay at half rate (asymmetric)
        bal = P.need_min / 60 - asleep_h
        deficit = max(0.0, deficit * 0.9 + (bal if bal > 0 else 0.5 * bal))
        acute = max(0.0, P.need_min / 60 - asleep_h)
        ar = P.ar_phi * ar + rng.gauss(0, P.ar_sd)
        readiness = (P.k_fit * fit / lref - P.k_fat * fat / lref + 0.25 * P.k_fat - P.k_sleep * deficit
                     - 0.25 * acute - 1.6 * ill[day] - 0.8 * stress[day] + ar)
        energy_lat = readiness + rng.gauss(0, 0.6)
        energy = 1 + sum(energy_lat > t for t in (-1.6, -0.6, 0.4, 1.4))
        observed_night = rng.random() >= cfg.p_missing_night
        if observed_night:
            _emit_sleep(samples, onset, wake, awake_min, rng)
            n_hrv = 1 + _poisson(rng, 3.5)
            span = (wake - onset).total_seconds()
            for _ in range(n_hrv):
                t = onset + timedelta(seconds=rng.uniform(0.05, 0.95) * span)
                v = P.ln_hrv_mu + P.a_hrv * readiness - 0.18 * ill[day] - 0.05 * stress[day] + rng.gauss(0, P.hrv_sample_sd)
                if rng.random() < cfg.p_artifact:
                    v += rng.choice([1.2, -1.0])
                samples.append(M.Sample(t, t + timedelta(seconds=60), M.HRV, max(5.5, min(240.0, math.exp(v))),
                                        WATCH_SRC, WATCH_DEV, "ms"))
            if rng.random() < cfg.p_third_party_hrv:
                t = onset
                while t < wake:
                    v = math.exp(P.ln_hrv_mu + 0.25 + rng.gauss(0, 0.45))
                    samples.append(M.Sample(t, t + timedelta(seconds=60), M.HRV, max(5.5, min(240.0, v)),
                                            THIRD_SRC, "", "ms"))
                    t += timedelta(minutes=5)
            # sleeping HR every 5 min
            t = onset
            shr_mu = P.rhr_mu - 4 - 0.7 * P.b_rhr * readiness + 6 * ill[day] + 1.5 * stress[day]
            while t < wake:
                samples.append(M.Sample(t, t, M.HR, round(shr_mu + rng.gauss(0, 2.5)), WATCH_SRC, WATCH_DEV, "count/min"))
                t += timedelta(minutes=5)
            for k in range(3):
                t = onset + timedelta(seconds=(k + 1) / 4 * span)
                samples.append(M.Sample(t, t, M.RESP, P.resp_mu + 1.1 * ill[day] + rng.gauss(0, 0.35),
                                        WATCH_SRC, WATCH_DEV, "count/min"))
            samples.append(M.Sample(onset, wake, M.TEMP, P.temp_mu + 0.45 * ill[day] + rng.gauss(0, 0.15),
                                    WATCH_SRC, WATCH_DEV, "degC"))
            samples.append(M.Sample(onset + timedelta(hours=2), onset + timedelta(hours=2), M.SPO2,
                                    min(100.0, 96.5 - 1.2 * ill[day] + rng.gauss(0, 0.8)), WATCH_SRC, WATCH_DEV, "%"))
        # -------- day D --------
        worn_day = observed_night or rng.random() < 0.7
        rhr_val = P.rhr_mu - P.b_rhr * readiness + 7 * ill[day] + 2 * stress[day] + rng.gauss(0, P.rhr_noise)
        if rng.random() < cfg.p_artifact:
            rhr_val += 15
        if worn_day:
            t = _dt(D, 20.0, tz)
            samples.append(M.Sample(t, t, M.RHR, round(rhr_val), WATCH_SRC, WATCH_DEV, "count/min"))
            for h in (10, 13, 16, 19):
                t = _dt(D, h + rng.random(), tz)
                samples.append(M.Sample(t, t, M.HR, round(P.rhr_mu + 25 + rng.gauss(0, 8)), WATCH_SRC, WATCH_DEV, "count/min"))
        # steps: watch + overlapping iPhone (dedup must not double count)
        steps_true = max(500, rng.gauss(7000, 2500)) * (0.4 if ill[day] > 0.5 else 1.0)
        for h in range(8, 22):
            a, b = _dt(D, h, tz), _dt(D, h + 1, tz)
            v = steps_true / 14
            if worn_day:
                samples.append(M.Sample(a, b, M.STEPS, v, WATCH_SRC, WATCH_DEV, "count"))
            if rng.random() < cfg.p_iphone_steps:
                samples.append(M.Sample(a, b, M.STEPS, v * rng.uniform(0.7, 1.0), PHONE_SRC, PHONE_DEV, "count"))
        # training
        kind = template[D.weekday()]
        load_true = 0.0
        if ill[day] > 0.4 or rng.random() < 0.12:
            kind = "rest"
        if kind != "rest":
            mins = {"strength": rng.uniform(35, 60), "cardio": rng.uniform(30, 60), "walk": rng.uniform(30, 70)}[kind]
            mins *= overload[day] if kind != "walk" else 1.0
            inten = {"strength": 0.45, "cardio": rng.uniform(0.55, 0.8), "walk": 0.35}[kind]
            inten = min(0.92, inten * (1.08 if overload[day] > 1 else 1.0))
            wake_local = wake.astimezone(tz)
            wake_h = wake_local.hour + wake_local.minute / 60
            ws = _dt(D, max(wake_h + 1.0, rng.choice([7.5, 12.0, 18.0, 19.5])), tz)
            we = ws + timedelta(minutes=mins)
            hr_rest = P.rhr_mu
            t, trimp = ws, 0.0
            hr_pts = []
            while t < we:
                base = hr_rest + inten * (P.hr_max - hr_rest)
                if kind == "strength":
                    base += 18 * math.sin((t - ws).total_seconds() / 90.0)
                elif kind == "cardio" and inten > 0.7:
                    base += 10 * math.sin((t - ws).total_seconds() / 240.0)
                hr = min(P.hr_max, base + rng.gauss(0, 3) + 3 * ill[day])
                hr_pts.append((t, hr))
                x = max(0.0, (hr - hr_rest) / (P.hr_max - hr_rest))
                trimp += (10 / 60) * x * 0.64 * math.exp(1.8 * x)
                t += timedelta(seconds=10)
            load_true = trimp * (P.strength_hr_factor if kind == "strength" else 1.0)
            if worn_day or True:  # workouts are always recorded (watch put on for training)
                for (t, hr) in hr_pts:
                    if rng.random() < 0.03:
                        continue  # dropouts
                    samples.append(M.Sample(t, t, M.HR, round(hr), WATCH_SRC, WATCH_DEV, "count/min"))
                act = {"strength": "TraditionalStrengthTraining", "cardio": "Cycling", "walk": "Walking"}[kind]
                workouts.append(M.Workout(ws, we, act, WATCH_SRC, WATCH_DEV, None))
                if rng.random() < cfg.p_rpe_logged:
                    rpe = min(10.0, max(1.0, round(load_true / mins / 0.35 + rng.gauss(0, 0.8))))
                    subjective.setdefault(D, {})["rpe"] = rpe
        # naps
        if rng.random() < 0.08:
            a = _dt(D, 13.5, tz)
            b = a + timedelta(minutes=rng.uniform(20, 90))
            samples.append(M.Sample(a, b, M.SLEEP, "unspecified", PHONE_SRC if rng.random() < 0.5 else WATCH_SRC, "", ""))
        subjective.setdefault(D, {})["energy"] = float(energy)
        truth.append({"date": D, "readiness": readiness, "energy": energy, "ill": ill[day] >= 0.5,
                      "ill_any": ill[day] > 0, "prodrome": prodrome[day], "deficit_h": deficit,
                      "fatigue": fat / lref, "fitness": fit / lref, "load_true": load_true,
                      "stress": stress[day] > 0, "observed_night": observed_night, "overload": overload[day] > 1,
                      "irregularity_min": P.irregularity_min, "asleep_h": asleep_h})
        fit = fit * a_fit + load_true * (1 - a_fit)
        fat = fat * a_fat + load_true * (1 - a_fat)
    # Apple exports whole-second timestamps
    samples = [M.Sample(x.start.replace(microsecond=0), x.end.replace(microsecond=0), x.kind, x.value,
                        x.source, x.device, x.unit) for x in samples]
    workouts = [M.Workout(w.start.replace(microsecond=0), w.end.replace(microsecond=0), w.activity, w.source,
                          w.device, w.rpe) for w in workouts]
    return SimResult(samples, workouts, subjective, truth, P, cfg)


def _poisson(rng: random.Random, lam: float) -> int:
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def _emit_sleep(samples, onset, wake, awake_min, rng):
    """Cycle core/deep/rem with interleaved awake bouts, Apple-style segments."""
    t = onset
    total = (wake - onset).total_seconds() / 60
    n_wakes = max(1, int(awake_min // 6))
    wake_times = sorted(rng.uniform(0.1, 0.95) * total for _ in range(n_wakes))
    stage_cycle = ["core", "deep", "core", "rem"]
    k = 0
    elapsed = 0.0
    wi = 0
    while elapsed < total - 0.5:
        if wi < len(wake_times) and elapsed >= wake_times[wi]:
            ln = min(6.0, total - elapsed)
            stg = "awake"
            wi += 1
        else:
            ln = min(rng.uniform(15, 35), total - elapsed)
            stg = stage_cycle[k % 4]
            k += 1
        a = onset + timedelta(minutes=elapsed)
        b = a + timedelta(minutes=ln)
        samples.append(M.Sample(a, b, M.SLEEP, stg, WATCH_SRC, WATCH_DEV, ""))
        elapsed += ln
