"""Plain data containers (no logic beyond trivial helpers)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


# Normalised kinds used throughout the engine
HR, HRV, RHR, RESP, SPO2, TEMP = "hr", "hrv_sdnn", "rhr", "resp", "spo2", "wrist_temp"
STEPS, ENERGY, EXERCISE, VO2 = "steps", "active_energy", "exercise_min", "vo2max"
EFFORT, EFFORT_EST, SLEEP = "effort", "effort_est", "sleep"

CUMULATIVE_KINDS = {STEPS, ENERGY, EXERCISE}
DISCRETE_KINDS = {HR, HRV, RHR, RESP, SPO2, TEMP, VO2, EFFORT, EFFORT_EST}

ASLEEP_STAGES = {"core", "deep", "rem", "unspecified"}
STAGES = ASLEEP_STAGES | {"awake", "inbed"}


@dataclass(frozen=True, order=True)
class Sample:
    start: datetime
    end: datetime
    kind: str
    value: float | str
    source: str = ""
    device: str = ""
    unit: str = ""

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()


@dataclass(frozen=True)
class Workout:
    start: datetime
    end: datetime
    activity: str                     # e.g. "TraditionalStrengthTraining", "Walking"
    source: str = ""
    device: str = ""
    rpe: float | None = None          # user rating 1-10 (WorkoutEffortScore or manual log)
    rpe_estimated: float | None = None  # Apple's EstimatedWorkoutEffortScore

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0

    @property
    def is_strength(self) -> bool:
        a = self.activity.lower()
        return any(k in a for k in ("strength", "functional", "crosstraining", "core", "hiit"))


@dataclass
class SleepSession:
    start: datetime                   # first asleep moment
    end: datetime                     # last asleep moment
    asleep_min: float
    awake_min: float
    stages_min: dict[str, float]
    asleep_intervals: list[tuple[datetime, datetime]]
    source: str = ""
    has_stages: bool = True

    @property
    def span_min(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0

    @property
    def efficiency(self) -> float | None:
        return self.asleep_min / self.span_min if self.span_min > 0 else None


@dataclass
class DailyInputs:
    """Everything the algorithms need for one wake-date. ``None`` = not measured."""
    day: date
    rhr: float | None = None
    hrv_ln_night: float | None = None     # mean ln(SDNN) of samples inside main sleep
    hrv_n: int = 0
    hrv_sdnn_mean: float | None = None
    hrv_ln_var: float | None = None       # within-night variance of ln(SDNN) samples
    sleep_hr_median: float | None = None
    sleep_hr_samples: list[float] = field(default_factory=list)
    resp: float | None = None
    wrist_temp: float | None = None
    spo2_mean: float | None = None
    spo2_min: float | None = None
    main_sleep: SleepSession | None = None
    naps_min: float = 0.0
    all_asleep_intervals: list[tuple[datetime, datetime]] = field(default_factory=list)
    workouts: list[Workout] = field(default_factory=list)
    workout_hr: list[list[tuple[datetime, float]]] = field(default_factory=list)
    steps: float | None = None
    worn: bool = False                   # any watch HR that calendar day
    vo2max: float | None = None
    subjective: dict[str, float] = field(default_factory=dict)  # energy/soreness/stress 1-5
    flags: list[str] = field(default_factory=list)

    @property
    def tst_min(self) -> float | None:
        return self.main_sleep.asleep_min if self.main_sleep else None
