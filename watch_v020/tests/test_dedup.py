from datetime import timedelta
from watch2 import models as M
from watch2.ingest import dedup
from conftest import dt, smp, W, WD, PH, PHD, TZ

PR = ("watch", "iphone")


def test_source_rank():
    assert dedup.source_rank(W, WD, PR) == 0
    assert dedup.source_rank(PH, PHD, PR) == 1
    assert dedup.source_rank("SomeApp", "", PR) == 2
    assert dedup.source_rank("SomeApp", WD, PR) == 0.5


def test_exact_duplicates():
    a = smp(dt(2026, 1, 1, 1), dt(2026, 1, 1, 1), M.HR, 60)
    out, n = dedup.drop_exact_duplicates([a, a, a])
    assert len(out) == 1 and n == 2


def test_steps_iphone_and_watch_not_double_counted():
    s = [smp(dt(2026, 1, 1, 8), dt(2026, 1, 1, 9), M.STEPS, 1000.0),
         smp(dt(2026, 1, 1, 8), dt(2026, 1, 1, 9), M.STEPS, 900.0, PH, PHD)]
    out = dedup.dedup_cumulative(s, PR)
    assert abs(sum(x.value for x in out) - 1000.0) < 1e-9


def test_partial_overlap_prorated():
    # watch 8:30-9:00 (500), phone 8:00-9:00 (1000) -> phone keeps 8:00-8:30 half = 500
    s = [smp(dt(2026, 1, 1, 8, 30), dt(2026, 1, 1, 9), M.STEPS, 500.0),
         smp(dt(2026, 1, 1, 8), dt(2026, 1, 1, 9), M.STEPS, 1000.0, PH, PHD)]
    out = dedup.dedup_cumulative(s, PR)
    assert abs(sum(x.value for x in out) - 1000.0) < 1e-9


def test_non_overlapping_sources_both_kept():
    s = [smp(dt(2026, 1, 1, 8), dt(2026, 1, 1, 9), M.STEPS, 100.0),
         smp(dt(2026, 1, 1, 10), dt(2026, 1, 1, 11), M.STEPS, 200.0, PH, PHD)]
    assert abs(sum(x.value for x in dedup.dedup_cumulative(s, PR)) - 300) < 1e-9


def test_third_party_hrv_dropped_when_watch_present():
    s = [smp(dt(2026, 1, 2, 2), dt(2026, 1, 2, 2, 1), M.HRV, 50.0)]
    s += [smp(dt(2026, 1, 2, 2) + timedelta(minutes=5 * k), dt(2026, 1, 2, 2, 1) + timedelta(minutes=5 * k),
              M.HRV, 80.0, "HRV-App", "") for k in range(20)]
    kept, rep = dedup.dedup_discrete(s, PR, TZ)
    assert [x.value for x in kept] == [50.0]
    assert rep[M.HRV]["dropped"] == 20


def test_third_party_used_when_only_source():
    s = [smp(dt(2026, 1, 2, 2), dt(2026, 1, 2, 2, 1), M.HRV, 80.0, "HRV-App", "")]
    kept, _ = dedup.dedup_discrete(s, PR, TZ)
    assert len(kept) == 1


def test_priority_configurable_chest_strap():
    s = [smp(dt(2026, 1, 1, 18), dt(2026, 1, 1, 18), M.HR, 150.0),
         smp(dt(2026, 1, 1, 18, 0, 5), dt(2026, 1, 1, 18, 0, 5), M.HR, 155.0, "Polar H10", "")]
    kept, _ = dedup.dedup_discrete(s, ("polar", "watch", "iphone"), TZ)
    assert [x.source for x in kept] == ["Polar H10"]
