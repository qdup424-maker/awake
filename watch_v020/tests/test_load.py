import math
from datetime import timedelta
from watch2 import load as L
from watch2.config import LoadParams, UserProfile
from conftest import dt

LP = LoadParams()


def _hr(n, v, step=5, t0=None):
    t0 = t0 or dt(2026, 1, 1, 18)
    return [(t0 + timedelta(seconds=step * k), v) for k in range(n)]


def test_banister_constant_hr_closed_form():
    hr = _hr(720, 150)                          # 60 min at 5 s
    r = L.integrate_hr(hr, hr[0][0], hr[0][0] + timedelta(minutes=60), 60, 190, 1.92, LP)
    x = (150 - 60) / 130
    assert abs(r["banister"] - 60 * x * 0.64 * math.exp(1.92 * x)) < 0.5
    assert r["coverage"] > 0.99
    assert abs(r["edwards"] - 60 * 3) < 0.5      # 150/190 = 79 % -> zone 3


def test_gap_not_bridged():
    t0 = dt(2026, 1, 1, 18)
    hr = _hr(120, 150, t0=t0) + _hr(120, 150, t0=t0 + timedelta(minutes=40))
    r = L.integrate_hr(hr, t0, t0 + timedelta(minutes=50), 60, 190, 1.92, LP)
    assert 0.35 < r["coverage"] < 0.45


def test_hr_below_rest_contributes_zero_and_above_max_capped():
    hr = _hr(120, 50)
    r = L.integrate_hr(hr, hr[0][0], hr[-1][0], 60, 190, 1.92, LP)
    assert r["banister"] == 0 and r["edwards"] == 0
    hr2 = _hr(120, 250)
    r2 = L.integrate_hr(hr2, hr2[0][0], hr2[-1][0], 60, 190, 1.92, LP)
    assert abs(r2["banister"] - 10 * 0.64 * math.exp(1.92)) < 0.1


def test_integration_beats_avg_hr_for_intervals():
    hr = _hr(360, 110) + _hr(360, 175, t0=dt(2026, 1, 1, 18, 30))
    r = L.integrate_hr(hr, hr[0][0], hr[-1][0], 60, 190, 1.92, LP)
    avg = L.avg_hr_trimp(r["mean_hr"], 60, 60, 190, 1.92)
    assert r["banister"] > avg                  # convexity: avg-HR underestimates


def test_session_load_rules():
    assert L.session_load(50, 0.9, 60, 7, True, 0.5, LP) == (210.0, "max(hr,srpe)")
    assert L.session_load(50, 0.9, 60, None, True, 0.5, LP)[1].startswith("hr_only")
    assert L.session_load(50, 0.2, 60, 6, False, 0.5, LP) == (180.0, "srpe_only(low_hr_coverage)")
    assert L.session_load(50, 0.9, 60, 6, False, 0.5, LP) == (50, "hr")


def test_ewma_and_display_inverse():
    a = L.ewma_step(0, 100, 7)
    assert abs(a - 100 * (1 - math.exp(-1 / 7))) < 1e-12
    d = L.display21(80, 100)
    assert abs(L.inverse_display21(d, 100) - 80) < 1e-9
    assert L.display21(80, None) is None
    assert abs(L.display21(65, 100) - 21 * (1 - math.exp(-0.65))) < 1e-12


def test_acwr_cap_holds_ratio():
    atl, ctl = 60.0, 55.0
    cap = L.acwr_cap(atl, ctl, LP)
    a2, c2 = L.ewma_step(atl, cap, 7), L.ewma_step(ctl, cap, 42)
    assert abs(a2 / c2 - LP.acwr_ramp_cap) < 1e-9
    assert L.acwr_cap(200.0, 10.0, LP) == 0.0


def test_hrmax_estimates():
    assert L.hr_max_estimate(UserProfile(hr_max_measured=191)) == (191.0, "measured")
    v, src = L.hr_max_estimate(UserProfile(age=30))
    assert abs(v - 187) < 1e-9 and src == "tanaka"
    assert L.hr_max_estimate(UserProfile(age=30), [195, 193])[1] == "observed>tanaka"
    assert L.hr_max_estimate(UserProfile(age=30), [230])[1] == "tanaka"   # single artefact ignored


def test_monotony():
    assert L.monotony_strain([10] * 6) == (None, None)
    m, s = L.monotony_strain([0, 100, 0, 100, 0, 100, 0])
    assert m is not None and s is not None and m < 1.5
