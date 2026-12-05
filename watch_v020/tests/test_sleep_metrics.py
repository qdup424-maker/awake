from datetime import date, timedelta
import numpy as np
from watch2 import sleep as S
from watch2.config import SleepParams
from conftest import dt, TZ

SP = SleepParams()


def _grid(day, h0, h1):
    return S.sleep_state_grid([(dt(day.year, day.month, day.day, 0) + timedelta(hours=h0),
                                dt(day.year, day.month, day.day, 0) + timedelta(hours=h1))], day, TZ)


def test_sri_perfectly_regular_is_100():
    days = [date(2026, 1, d) for d in range(1, 8)]
    grids = [_grid(d, 0, 8) for d in days]
    assert S.sri(grids, 4) == 100.0


def test_sri_decreases_with_irregularity_and_bounds():
    days = [date(2026, 1, d) for d in range(1, 8)]
    reg = S.sri([_grid(d, 0, 8) for d in days], 4)
    irr = S.sri([_grid(d, 0 + 3 * (k % 2), 8 + 3 * (k % 2)) for k, d in enumerate(days)], 4)
    assert irr < reg and -100 <= irr <= 100
    # asleep vs awake at every minute -> -100 (opposite states)
    g1 = np.ones(1440, dtype=bool); g0 = np.zeros(1440, dtype=bool)
    assert S.sri([g1, g0, g1, g0, g1], 4) == -100.0


def test_sri_missing_days_excluded_not_counted_awake():
    days = [date(2026, 1, d) for d in range(1, 8)]
    grids = [_grid(d, 0, 8) for d in days]
    grids[3] = None
    assert S.sri(grids, 4) == 100.0             # 4 valid pairs remain
    grids[1] = None
    assert S.sri(grids, 4) is None               # only 2 valid pairs


def test_grid_cross_midnight_window():
    g = S.sleep_state_grid([(dt(2026, 1, 1, 23), dt(2026, 1, 2, 7))], date(2026, 1, 2), TZ)
    assert g.sum() == 480 and g[11 * 60] and not g[10 * 60]


def test_debt_surplus_repays_missing_decays_cap():
    d = S.update_debt(0, 480, 360, SP)
    assert d == 120
    d2 = S.update_debt(d, 480, 600, SP)          # 2 h surplus repays
    assert d2 < 10
    d3 = S.update_debt(120, 480, None, SP)      # missing night adds nothing
    assert 0 < d3 < 120
    assert S.update_debt(0, 480, 0, SP) == 480
    big = 0
    for _ in range(100):
        big = S.update_debt(big, 480, 0, SP)
    assert big == SP.debt_cap_min
    assert S.update_debt(0, 480, 900, SP) == 0   # never negative


def test_target_tonight_capped():
    assert S.target_tonight(480, 90, SP) == 510
    assert S.target_tonight(480, 900, SP) == 480 + SP.need_debt_cap_min


def test_sleep_score_components_and_missing():
    sc, comp = S.sleep_score(480, 480, 80, 0.9, SP)
    assert comp == {"sufficiency": 100.0, "regularity": 80.0, "continuity": 100.0}
    assert abs(sc - (100 * .55 + 80 * .25 + 100 * .2)) < 1e-9
    sc2, comp2 = S.sleep_score(240, 480, None, None, SP)
    assert sc2 == 50.0 and "regularity" not in comp2
    assert S.sleep_score(None, 480, 80, 0.9, SP)[0] is None
    assert S.sleep_score(480, 480, -50, 1.0, SP)[1]["regularity"] == 0.0
