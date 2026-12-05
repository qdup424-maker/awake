"""Streaming, read-only parser for Apple Health ``export.xml`` (or ``export.zip``).

Design notes (from reading simonw/healthkit-to-sqlite [Apache-2.0] and
tdda/applehealthdata [MIT]):
* healthkit-to-sqlite streams with ``XMLPullParser`` and clears the root after
  each element -> constant memory. We use the same idea via ``iterparse``.
* applehealthdata loads the whole tree -> unusable for multi-GB exports.
* Neither de-duplicates across sources; that is done in ``dedup.py``.

Security: the export contains an internal DTD only. Python's expat does not
fetch external entities and (>=2.4.1) has billion-laughs protection. The file
is opened read-only; nothing is ever written back.
"""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import IO, Iterator
from xml.etree.ElementTree import iterparse

from .. import models as M

QUANTITY_MAP = {
    "HKQuantityTypeIdentifierHeartRate": M.HR,
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": M.HRV,
    "HKQuantityTypeIdentifierRestingHeartRate": M.RHR,
    "HKQuantityTypeIdentifierRespiratoryRate": M.RESP,
    "HKQuantityTypeIdentifierOxygenSaturation": M.SPO2,
    "HKQuantityTypeIdentifierAppleSleepingWristTemperature": M.TEMP,
    "HKQuantityTypeIdentifierStepCount": M.STEPS,
    "HKQuantityTypeIdentifierActiveEnergyBurned": M.ENERGY,
    "HKQuantityTypeIdentifierAppleExerciseTime": M.EXERCISE,
    "HKQuantityTypeIdentifierVO2Max": M.VO2,
    "HKQuantityTypeIdentifierWorkoutEffortScore": M.EFFORT,
    "HKQuantityTypeIdentifierEstimatedWorkoutEffortScore": M.EFFORT_EST,
}

SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
SLEEP_VALUE_MAP = {
    "HKCategoryValueSleepAnalysisInBed": "inbed",
    "HKCategoryValueSleepAnalysisAsleep": "unspecified",            # pre-iOS16
    "HKCategoryValueSleepAnalysisAsleepUnspecified": "unspecified",
    "HKCategoryValueSleepAnalysisAsleepCore": "core",
    "HKCategoryValueSleepAnalysisAsleepDeep": "deep",
    "HKCategoryValueSleepAnalysisAsleepREM": "rem",
    "HKCategoryValueSleepAnalysisAwake": "awake",
}

TS_FMT = "%Y-%m-%d %H:%M:%S %z"


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, TS_FMT)


def _norm_value(kind: str, value: float, unit: str) -> float:
    if kind == M.SPO2 and value <= 1.0:          # exported as fraction
        return value * 100.0
    if kind == M.TEMP and unit.lower() in ("degf", "°f"):
        return (value - 32.0) * 5.0 / 9.0
    if kind == M.ENERGY and unit.lower() == "kj":
        return value / 4.184
    return value


def _open(path: str | Path) -> IO[bytes]:
    path = Path(path)
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path, "r")
        name = next(n for n in zf.namelist() if n.endswith("export.xml") and "cda" not in n.lower())
        return zf.open(name, "r")
    return open(path, "rb")


def iter_export(src: str | Path | IO[bytes]) -> Iterator[M.Sample | M.Workout]:
    """Yield normalised Samples and Workouts. Unknown record types are skipped."""
    fh = src if hasattr(src, "read") else _open(src)
    try:
        ctx = iterparse(fh, events=("start", "end"))
        root = None
        for event, el in ctx:
            if event == "start":
                if root is None:
                    root = el
                continue
            tag = el.tag
            if tag == "Record":
                rec = _record(el)
                if rec is not None:
                    yield rec
                if root is not None:
                    root.clear()
            elif tag == "Workout":
                yield _workout(el)
                if root is not None:
                    root.clear()
    finally:
        if not hasattr(src, "read"):
            fh.close()


def _record(el) -> M.Sample | None:
    a = el.attrib
    t = a.get("type", "")
    src, dev, unit = a.get("sourceName", ""), a.get("device", ""), a.get("unit", "")
    try:
        start, end = parse_ts(a["startDate"]), parse_ts(a["endDate"])
    except (KeyError, ValueError):
        return None
    if t == SLEEP_TYPE:
        stage = SLEEP_VALUE_MAP.get(a.get("value", ""))
        if stage is None:
            return None
        return M.Sample(start, end, M.SLEEP, stage, src, dev, "")
    kind = QUANTITY_MAP.get(t)
    if kind is None:
        return None
    try:
        v = float(a["value"])
    except (KeyError, ValueError):
        return None
    return M.Sample(start, end, kind, _norm_value(kind, v, unit), src, dev, unit)


def _workout(el) -> M.Workout:
    a = el.attrib
    act = a.get("workoutActivityType", "").replace("HKWorkoutActivityType", "")
    rpe = None
    for child in el:
        if child.tag == "MetadataEntry" and child.attrib.get("key") in ("RPE", "HKWorkoutEffortScore"):
            try:
                rpe = float(child.attrib.get("value", "").split()[0])
            except (ValueError, IndexError):
                pass
    return M.Workout(parse_ts(a["startDate"]), parse_ts(a["endDate"]), act,
                     a.get("sourceName", ""), a.get("device", ""), rpe)


def load_export(src) -> tuple[list[M.Sample], list[M.Workout]]:
    samples, workouts = [], []
    for item in iter_export(src):
        (workouts if isinstance(item, M.Workout) else samples).append(item)
    return samples, workouts


def load_export_bytes(data: bytes):
    return load_export(io.BytesIO(data))
