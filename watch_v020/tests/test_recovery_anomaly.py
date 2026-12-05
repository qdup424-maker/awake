from watch2 import recovery as R, anomaly as A, fatigue as F
from watch2.config import RecoveryParams, AnomalyParams

RP, AP = RecoveryParams(), AnomalyParams()


def test_components_clip_and_one_sided():
    c = R.components(5.0, -5.0, -2.0, 600, 480, RP)
    assert c["hrv"] == RP.clip_high and c["rhr"] == RP.clip_high
    assert c["resp"] == 0.0 and c["sleep"] == 0.0     # low resp / long sleep give no bonus
    c2 = R.components(-9, 9, 3, 240, 480, RP)
    assert c2["hrv"] == RP.clip_low and c2["rhr"] == RP.clip_low and c2["resp"] == -3 and c2["sleep"] == RP.clip_low


def test_composite_requires_autonomic_signal():
    assert R.composite({"sleep": -1.0, "resp": 0.0}, RP) is None
    assert R.composite({"rhr": 1.0}, RP) == 1.0


def test_calibration_median_is_50():
    prior = [x / 10 for x in range(-10, 11)]
    rec, m = R.calibrate(0.0, prior, {"hrv": 0.0}, RP)
    assert abs(rec - 50) < 1e-9 and m == "self_calibrated"
    rec2, m2 = R.calibrate(0.0, prior[:5], {"hrv": 0.0, "rhr": 0.0}, RP)
    assert abs(rec2 - 50) < 1e-9 and m2 == "analytic_variance"


def test_zone_boundaries():
    assert R.zone(67.0, RP) == "green" and R.zone(66.99, RP) == "yellow"
    assert R.zone(34.0, RP) == "yellow" and R.zone(33.99, RP) == "red"
    assert R.zone(None, RP) is None


def test_reliability_factor():
    f1 = R.hrv_reliability_factor([0.1] * 10, [0.0, 0.3] * 10, 1)
    f6 = R.hrv_reliability_factor([0.1] * 10, [0.0, 0.3] * 10, 6)
    assert 0 < f1 < f6 < 1
    assert R.hrv_reliability_factor([0.1] * 3, [0.0] * 20, 3) is None


def test_cusum():
    s = 0.0
    for _ in range(3):
        s = A.cusum_step(s, 3.0, AP)
    assert s == 6.0
    assert A.cusum_step(6.0, None, AP) == 3.0
    assert A.cusum_step(0.0, -5, AP) == 0.0
    assert A.cusum_step(7.9, 10, AP) == 2 * AP.cusum_h


def test_anomaly_levels():
    z = {"hr": 2.5, "hrv_drop": 2.2, "resp": 0, "temp": 0}
    fl = A.signal_flags(z, None, AP)
    assert set(fl) == {"hr", "hrv_drop"}
    assert A.level(fl, fl, z, 0, [], True, AP)[0] == "red"
    assert A.level(fl, [], z, 0, [], True, AP)[0] == "yellow"
    assert A.level([], [], {"hr": 3.5}, 0, [], True, AP, {"hr": 1})[0] == "green"   # 1-day spike
    assert A.level([], [], {"hr": 3.5}, 0, [], True, AP, {"hr": 3.2})[0] == "yellow"
    assert A.level([], [], {}, 0, ["rhr>100"], False, AP)[0] == "red"
    assert A.level([], [], {}, 0, [], False, AP)[0] is None
    assert A.signal_flags({"temp": 0.5}, 0.6, AP) == ["temp"]


def test_fatigue_classifier():
    assert F.classify([], None, None, None)[0] == "insufficient_data"
    assert F.classify(["below"] * 3, 0.5, 1.3, None)[0] == "fatigue_accumulating"
    assert F.classify(["below"] * 3, 0.5, 0.8, None)[0] == "non_training_stress"
    assert F.classify(["within", "below", "below"], 0.5, 1.3, None)[0] == "stable"
    assert F.classify(["above"] * 3, -0.5, 1.0, None)[0] == "positive_adaptation"
    assert F.classify(["above"] * 3, -0.5, 1.4, None)[0] == "saturation_watch"
    assert F.classify(["within"], 0, 1, "red")[0] == "possible_illness"
