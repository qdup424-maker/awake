"""Configuration: user profile + algorithm parameters.

All parameters are explicit, versioned and hashed so every number in a report
can be traced to the exact parameter set that produced it. Changing any value
changes ``params_hash``; the prediction ledger stores that hash.

Personal values (age, HRmax, plan) belong in a *local* config.toml that is
git-ignored; nothing personal is hard-coded here.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UserProfile:
    timezone: str = "Asia/Shanghai"
    age: int | None = None
    sex: str | None = None              # "male" | "female" | None (Banister k)
    hr_max_measured: float | None = None  # lab / field test value, beats/min
    sleep_need_min: float = 480.0       # self-reported need; replaced only after validation
    # weekly plan: weekday (0=Mon) -> "strength" | "endurance" | "walk" | "rest"
    plan: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityParams:
    # plausible physiological ranges (identical to v0.1, adopted unchanged)
    rhr: tuple[float, float] = (30.0, 120.0)
    hrv_sdnn: tuple[float, float] = (5.0, 250.0)
    resp: tuple[float, float] = (8.0, 30.0)
    spo2: tuple[float, float] = (80.0, 100.0)
    hr: tuple[float, float] = (25.0, 230.0)
    wrist_temp: tuple[float, float] = (30.0, 40.0)
    sleep_session_max_h: float = 14.0


@dataclass(frozen=True)
class SleepParams:
    merge_gap_min: float = 180.0        # v0.1 rule, kept: segments < 3 h apart = one sleep
    nap_min_duration: float = 10.0      # ignore asleep blips shorter than this as naps
    debt_tau_days: float = 14.0         # decay time-constant of debt (heuristic, configurable)
    debt_cap_min: float = 20 * 60.0
    need_debt_fraction: float = 1 / 3   # tonight's target = need + debt/3 (v0.1 rule) ...
    need_debt_cap_min: float = 90.0     # ... but capped (new safety cap)
    sri_window_days: int = 7
    sri_min_pairs: int = 4              # min consecutive-day pairs with full coverage
    w_sufficiency: float = 0.55
    w_regularity: float = 0.25
    w_continuity: float = 0.20
    efficiency_ideal: float = 0.90


@dataclass(frozen=True)
class BaselineParams:
    window_days: int = 60               # Plews/Altini-style ~2-month normal range
    min_n_formal: int = 14
    min_n_provisional: int = 7
    # floors on the robust scale prevent division by ~0 on very stable signals
    floor_ln_hrv: float = 0.05
    floor_rhr: float = 1.0
    floor_resp: float = 0.25
    floor_temp: float = 0.10
    floor_sleep_hr: float = 1.0


@dataclass(frozen=True)
class RecoveryParams:
    w_hrv: float = 0.45
    w_rhr: float = 0.35
    w_resp: float = 0.10                # one-sided: only elevation penalised
    w_sleep: float = 0.10               # one-sided: only insufficient sleep penalised
    clip_low: float = -3.0
    clip_high: float = 2.0
    sleep_ratio_per_sd: float = 0.15    # 15 % short of need ~ -1 SD
    green: float = 67.0
    red: float = 34.0
    calib_min_history: int = 14
    assumed_corr: float = 0.3           # only used before calib history exists
    # --- switches evaluated on the DEV set (see docs/TEST_REPORT.md) ---
    hrv_log: bool = True                # ln(SDNN) vs raw SDNN
    one_sided: bool = True              # resp / sleep only penalise
    hrv_reliability: bool = True        # empirical-Bayes shrinkage of nightly HRV z by n samples (adopted after DEV test)
    w_sleep_hr: float = 0.15            # nocturnal sleeping-HR component (adopted after DEV test)


@dataclass(frozen=True)
class LoadParams:
    atl_tau: float = 7.0
    ctl_tau: float = 42.0
    max_gap_s: float = 120.0            # HR gaps longer than this are not interpolated
    min_hr_coverage: float = 0.5
    k_male: float = 1.92
    k_female: float = 1.67
    k_unknown: float = 1.80
    srpe_c_init: float = 0.5            # v0.1 start value for sRPE->TRIMP scale
    acwr_high: float = 1.5
    acwr_ramp_cap: float = 1.3
    ctl_min_days: int = 28
    display_k_target: float = 0.65      # v0.1 0-21 display mapping, kept for familiarity


@dataclass(frozen=True)
class AnomalyParams:
    cusum_k: float = 1.0               # k = delta/2 for a >=2 SD shift (Page 1954)
    cusum_h: float = 4.0
    z_single: float = 2.0
    z_strong: float = 3.0
    persist_days: int = 2
    temp_delta_c: float = 0.5           # absolute wrist temp deviation worth flagging
    spo2_low: float = 92.0
    rhr_abs_high: float = 100.0


@dataclass(frozen=True)
class Params:
    quality: QualityParams = QualityParams()
    sleep: SleepParams = SleepParams()
    baseline: BaselineParams = BaselineParams()
    recovery: RecoveryParams = RecoveryParams()
    load: LoadParams = LoadParams()
    anomaly: AnomalyParams = AnomalyParams()
    source_priority: tuple[str, ...] = ("watch", "iphone")  # substrings, case-insensitive

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def params_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def _merge(dc_type, base, overrides: dict):
    kw = {}
    for f in dataclasses.fields(dc_type):
        if f.name in overrides:
            v = overrides[f.name]
            cur = getattr(base, f.name)
            if dataclasses.is_dataclass(cur):
                v = _merge(type(cur), cur, v)
            elif isinstance(cur, tuple) and isinstance(v, list):
                v = tuple(v)
            kw[f.name] = v
        else:
            kw[f.name] = getattr(base, f.name)
    return dc_type(**kw)


def load_config(path: str | Path | None) -> tuple[UserProfile, Params]:
    """Load ``config.toml`` ([profile] and [params.*] tables). Missing file -> defaults."""
    if path is None or not Path(path).exists():
        return UserProfile(), Params()
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    prof = _merge(UserProfile, UserProfile(), raw.get("profile", {}))
    params = _merge(Params, Params(), raw.get("params", {}))
    return prof, params
