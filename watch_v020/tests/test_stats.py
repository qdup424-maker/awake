import math
from watch2 import stats as S


def test_median_mad_robust():
    assert S.median([3, 1, 2]) == 2
    assert S.median([1, 2, 3, 4]) == 2.5
    assert S.median([]) is None
    c, s = S.robust_center_scale([10, 10, 10, 11, 9, 100])
    assert c == 10 and 0 < s < 5          # outlier 100 barely moves robust scale


def test_robust_scale_floor_and_ties():
    c, s = S.robust_center_scale([5, 5, 5, 5], floor=1.0)
    assert c == 5 and s == 1.0


def test_norm_cdf():
    assert abs(S.norm_cdf(0) - 0.5) < 1e-12
    assert abs(S.norm_cdf(1.96) - 0.975) < 1e-3


def test_spearman_known():
    assert abs(S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert S.spearman([1, None, 3, 4], [1, 2, None, 4]) is None  # only 2 pairs


def test_auc_known():
    assert S.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert S.auc([0.5, 0.5], [1, 0]) == 0.5
    assert S.auc([1, 2], [1, 1]) is None


def test_theil_sen():
    assert abs(S.theil_sen_slope([0, 1, 2, 3, 40]) - 1) < 1e-9
    assert S.theil_sen_slope([1, 2]) is None


def test_bootstrap_deterministic():
    data = list(range(30))
    a = S.bootstrap_ci(lambda x: sum(x) / len(x), data, n_boot=200, seed=1)
    b = S.bootstrap_ci(lambda x: sum(x) / len(x), data, n_boot=200, seed=1)
    assert a == b and a[0] < 14.5 < a[1]
