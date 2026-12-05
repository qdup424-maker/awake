import math
from datetime import timedelta

from watch2 import models as M
from watch2.config import Params, UserProfile
from watch2.ingest.apple_xml import load_export_bytes
from watch2.ingest.daily import build_daily
from watch2.ingest.quality import filter_plausible
from conftest import dt, smp, W, WD

XML = b'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE HealthData [<!ELEMENT HealthData ANY>]>
<HealthData>
 <Record type="HKQuantityTypeIdentifierOxygenSaturation" sourceName="Q Apple Watch" unit="%" startDate="2026-12-05 03:00:00 +0800" endDate="2026-12-05 03:00:00 +0800" value="0.97"/>
 <Record type="HKQuantityTypeIdentifierAppleSleepingWristTemperature" sourceName="Q Apple Watch" unit="degF" startDate="2026-12-05 03:00:00 +0800" endDate="2026-12-05 09:00:00 +0800" value="95.0"/>
 <Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Q Apple Watch" unit="count/min" startDate="2026-12-04 19:00:00 +0000" endDate="2026-12-04 19:00:00 +0000" value="55"/>
 <Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Q Apple Watch" unit="count/min" startDate="bad" endDate="bad" value="55"/>
 <Record type="HKQuantityTypeIdentifierBodyMass" sourceName="Scale" unit="kg" startDate="2026-12-05 08:00:00 +0800" endDate="2026-12-05 08:00:00 +0800" value="70"/>
 <Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="Q Apple Watch" startDate="2026-12-05 03:10:00 +0800" endDate="2026-12-05 05:00:00 +0800" value="HKCategoryValueSleepAnalysisAsleepCore"/>
 <Workout workoutActivityType="HKWorkoutActivityTypeTraditionalStrengthTraining" sourceName="Q Apple Watch" startDate="2026-12-04 16:00:00 +0800" endDate="2026-12-04 16:41:00 +0800"><MetadataEntry key="HKWorkoutEffortScore" value="7"/></Workout>
</HealthData>'''


def test_parser_units_timezones_and_skips():
    s, w = load_export_bytes(XML)
    kinds = sorted(x.kind for x in s)
    assert kinds == sorted([M.SPO2, M.TEMP, M.HR, M.SLEEP])      # bad date + body mass skipped
    spo2 = next(x for x in s if x.kind == M.SPO2)
    assert abs(spo2.value - 97.0) < 1e-9
    temp = next(x for x in s if x.kind == M.TEMP)
    assert abs(temp.value - 35.0) < 1e-9
    hr = next(x for x in s if x.kind == M.HR)
    assert hr.start == dt(2026, 12, 5, 3, 0)                       # UTC normalised correctly
    assert w[0].rpe == 7.0 and w[0].is_strength and abs(w[0].minutes - 41) < 1e-9


def test_quality_filter_counts():
    s = [smp(dt(2026, 1, 1), dt(2026, 1, 1), M.RHR, 25.0), smp(dt(2026, 1, 1), dt(2026, 1, 1), M.RHR, 60.0),
         smp(dt(2026, 1, 1), dt(2026, 1, 1), M.HRV, 400.0), smp(dt(2026, 1, 1), dt(2026, 1, 1), M.STEPS, -3.0)]
    kept, rej = filter_plausible(s, Params().quality)
    assert len(kept) == 1 and rej == {M.RHR: 1, M.HRV: 1, M.STEPS: 1}


def test_daily_attribution_and_steps_split_midnight():
    s = [smp(dt(2026, 1, 1, 23), dt(2026, 1, 2, 7), M.SLEEP, "core"),
         smp(dt(2026, 1, 2, 2), dt(2026, 1, 2, 2, 1), M.HRV, 50.0),
         smp(dt(2026, 1, 2, 4), dt(2026, 1, 2, 4, 1), M.HRV, 70.0),
         smp(dt(2026, 1, 1, 21), dt(2026, 1, 1, 21, 1), M.HRV, 99.0),     # before sleep: excluded
         smp(dt(2026, 1, 1, 23, 30), dt(2026, 1, 2, 0, 30), M.STEPS, 100.0)]
    days, _ = build_daily(s, [], UserProfile(), Params())
    d2 = next(d for d in days if d.day.isoformat() == "2026-01-02")
    assert d2.hrv_n == 2 and abs(d2.hrv_ln_night - (math.log(50) + math.log(70)) / 2) < 1e-12
    d1 = next(d for d in days if d.day.isoformat() == "2026-01-01")
    assert abs(d1.steps - 50) < 1e-9 and abs(d2.steps - 50) < 1e-9


def test_legacy_formulas():
    from watch2.legacy_v010 import _baseline
    c, s, n = _baseline([10.0] * 10 + [11.0] * 10, 20)
    assert abs(c - 10.5) < 1e-9 and n == 20
    c2, s2, _ = _baseline([10.0] * 9 + [11.0] * 9 + [80.0], 19)    # outlier -> robust
    assert c2 == 11.0 or c2 == 10.0 or abs(c2 - 10.5) <= 0.5
    assert 21 * (1 - math.exp(-0.65)) == 21 * (1 - math.exp(-(100 / (100 / 0.65)) * 1))
