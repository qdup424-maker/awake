from datetime import date, timedelta
from watch2 import models as M
from watch2.config import QualityParams, SleepParams
from watch2.ingest.sleep import build_sleep, union_intervals
from conftest import dt, smp, W, WD, PH, PHD, TZ

PR = ("watch", "iphone")
SP, Q = SleepParams(), QualityParams()


def test_cross_midnight_not_split_and_assigned_to_wake_date():
    segs = [smp(dt(2026, 1, 1, 23), dt(2026, 1, 2, 3), M.SLEEP, "core"),
            smp(dt(2026, 1, 2, 3), dt(2026, 1, 2, 7), M.SLEEP, "rem")]
    res, _ = build_sleep(segs, TZ, SP, Q, PR)
    assert list(res) == [date(2026, 1, 2)]
    main, naps = res[date(2026, 1, 2)]
    assert main.asleep_min == 480 and naps == []


def test_gap_under_3h_merged_over_3h_split():
    segs = [smp(dt(2026, 1, 2, 0), dt(2026, 1, 2, 3), M.SLEEP, "core"),
            smp(dt(2026, 1, 2, 5), dt(2026, 1, 2, 8), M.SLEEP, "core")]   # 2 h gap
    main, _ = build_sleep(segs, TZ, SP, Q, PR)[0][date(2026, 1, 2)]
    assert main.asleep_min == 360 and main.span_min == 480
    assert abs(main.efficiency - 0.75) < 1e-9
    segs2 = [smp(dt(2026, 1, 2, 0), dt(2026, 1, 2, 6), M.SLEEP, "core"),
             smp(dt(2026, 1, 2, 13), dt(2026, 1, 2, 14), M.SLEEP, "unspecified")]  # nap
    main, naps = build_sleep(segs2, TZ, SP, Q, PR)[0][date(2026, 1, 2)]
    assert main.asleep_min == 360 and len(naps) == 1 and naps[0].asleep_min == 60


def test_late_sleeper_main_sleep():
    # late-sleeper pattern 03:00-12:30: midpoint 07:45 -> main sleep, not nap
    segs = [smp(dt(2026, 12, 5, 3, 0), dt(2026, 12, 5, 12, 30), M.SLEEP, "core")]
    main, naps = build_sleep(segs, TZ, SP, Q, PR)[0][date(2026, 12, 5)]
    assert main is not None and naps == []


def test_afternoon_short_only_is_nap_not_main():
    segs = [smp(dt(2026, 1, 2, 13), dt(2026, 1, 2, 14, 30), M.SLEEP, "unspecified")]
    main, naps = build_sleep(segs, TZ, SP, Q, PR)[0][date(2026, 1, 2)]
    assert main is None and len(naps) == 1


def test_duplicate_night_from_other_source_dropped():
    segs = [smp(dt(2026, 1, 2, 0), dt(2026, 1, 2, 7), M.SLEEP, "core"),
            smp(dt(2026, 1, 1, 23, 30), dt(2026, 1, 2, 7, 30), M.SLEEP, "unspecified", "SleepApp", "")]
    res, notes = build_sleep(segs, TZ, SP, Q, PR)
    main, naps = res[date(2026, 1, 2)]
    assert main.source == W and main.asleep_min == 420 and naps == []
    assert notes["duplicate_sessions_dropped"] == 1


def test_inbed_only_ignored_and_awake_counted():
    segs = [smp(dt(2026, 1, 1, 23), dt(2026, 1, 2, 8), M.SLEEP, "inbed", PH, PHD),
            smp(dt(2026, 1, 2, 0), dt(2026, 1, 2, 3), M.SLEEP, "core"),
            smp(dt(2026, 1, 2, 3), dt(2026, 1, 2, 3, 20), M.SLEEP, "awake"),
            smp(dt(2026, 1, 2, 3, 20), dt(2026, 1, 2, 7), M.SLEEP, "deep")]
    main, _ = build_sleep(segs, TZ, SP, Q, PR)[0][date(2026, 1, 2)]
    assert main.awake_min == 20 and main.asleep_min == 400 and main.has_stages


def test_overlapping_stage_segments_not_double_counted():
    segs = [smp(dt(2026, 1, 2, 0), dt(2026, 1, 2, 4), M.SLEEP, "core"),
            smp(dt(2026, 1, 2, 3), dt(2026, 1, 2, 6), M.SLEEP, "rem")]
    main, _ = build_sleep(segs, TZ, SP, Q, PR)[0][date(2026, 1, 2)]
    assert main.asleep_min == 360


def test_too_long_session_rejected():
    segs = [smp(dt(2026, 1, 1, 0), dt(2026, 1, 1, 16), M.SLEEP, "core")]
    res, notes = build_sleep(segs, TZ, SP, Q, PR)
    assert res == {} and notes["too_long_dropped"] == 1


def test_union_intervals():
    a = dt(2026, 1, 1, 0)
    iv = union_intervals([(a, a + timedelta(hours=2)), (a + timedelta(hours=1), a + timedelta(hours=3)),
                          (a + timedelta(hours=5), a + timedelta(hours=6))])
    assert len(iv) == 2 and iv[0][1] == a + timedelta(hours=3)
