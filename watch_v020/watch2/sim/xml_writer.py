"""Write samples/workouts as an Apple-Health-format export.xml (for end-to-end tests)."""
from __future__ import annotations

from xml.sax.saxutils import quoteattr

from .. import models as M
from ..ingest.apple_xml import QUANTITY_MAP, SLEEP_VALUE_MAP, TS_FMT

_REV_Q = {v: k for k, v in QUANTITY_MAP.items()}
_REV_S = {"inbed": "HKCategoryValueSleepAnalysisInBed", "unspecified": "HKCategoryValueSleepAnalysisAsleepUnspecified",
          "core": "HKCategoryValueSleepAnalysisAsleepCore", "deep": "HKCategoryValueSleepAnalysisAsleepDeep",
          "rem": "HKCategoryValueSleepAnalysisAsleepREM", "awake": "HKCategoryValueSleepAnalysisAwake"}
_UNIT = {M.HR: "count/min", M.HRV: "ms", M.RHR: "count/min", M.RESP: "count/min", M.SPO2: "%",
         M.TEMP: "degC", M.STEPS: "count", M.ENERGY: "kcal", M.EXERCISE: "min", M.VO2: "mL/min·kg",
         M.EFFORT: "appleEffortScore", M.EFFORT_EST: "appleEffortScore"}


def write_export(path, samples, workouts) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE HealthData [\n<!ELEMENT HealthData ANY>\n]>\n')
        fh.write('<HealthData locale="zh_CN">\n')
        for s in samples:
            a = {"sourceName": s.source, "device": s.device, "startDate": s.start.strftime(TS_FMT),
                 "endDate": s.end.strftime(TS_FMT), "creationDate": s.end.strftime(TS_FMT)}
            if s.kind == M.SLEEP:
                a["type"] = "HKCategoryTypeIdentifierSleepAnalysis"
                a["value"] = _REV_S[s.value]
            else:
                a["type"] = _REV_Q[s.kind]
                v = float(s.value)
                if s.kind == M.SPO2:
                    v = v / 100.0
                a["unit"] = _UNIT.get(s.kind, "")
                a["value"] = repr(v)
            fh.write("  <Record " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in a.items()) + "/>\n")
        for w in workouts:
            a = {"workoutActivityType": "HKWorkoutActivityType" + w.activity, "sourceName": w.source,
                 "device": w.device, "duration": f"{w.minutes:.3f}", "durationUnit": "min",
                 "startDate": w.start.strftime(TS_FMT), "endDate": w.end.strftime(TS_FMT)}
            fh.write("  <Workout " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in a.items()) + ">\n")
            if w.rpe is not None:
                fh.write(f'    <MetadataEntry key="RPE" value="{w.rpe}"/>\n')
            fh.write("  </Workout>\n")
        fh.write("</HealthData>\n")
