from watch2.baseline import baseline_at, rolling_mean


def test_strictly_prior_no_leakage():
    s = [1.0] * 20 + [100.0]
    b = baseline_at(s, 20, 60, 0.1, 7, 14)
    assert b.center == 1.0             # today's 100 not included
    assert b.z(100.0) > 100


def test_status_thresholds():
    s = [float(i % 3) for i in range(30)]
    assert baseline_at(s, 6, 60, 0.1, 7, 14).status == "none"
    assert baseline_at(s, 7, 60, 0.1, 7, 14).status == "provisional"
    assert baseline_at(s, 13, 60, 0.1, 7, 14).status == "provisional"
    assert baseline_at(s, 14, 60, 0.1, 7, 14).status == "ok"
    assert baseline_at(s, 6, 60, 0.1, 7, 14).z(1.0) is None   # no z before n>=7


def test_missing_values_skipped_and_window():
    s = [None, 1.0, None, 2.0] + [3.0] * 100
    b = baseline_at(s, 104, 60, 0.1, 7, 14)
    assert b.n == 60 and b.center == 3.0


def test_rolling_mean_min_n():
    assert rolling_mean([1, None, None, None, None, None, 2], 6) is None
    assert rolling_mean([1, None, 3, None, None, None, 2], 6) == 2
