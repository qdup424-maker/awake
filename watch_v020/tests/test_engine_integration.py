"""End-to-end: XML round trip, no look-ahead, determinism, robustness, missing data."""
import copy
import dataclasses
import hashlib
import json
import zipfile
from datetime import date

import pytest

from watch2 import models as M
from watch2.config import Params, UserProfile
from watch2.engine import run_v02
from watch2.legacy_v010 import run_v01
from watch2.ingest.apple_xml import load_export
from watch2.ingest.daily import build_daily
from watch2.sim.simulator import SimConfig, simulate
from watch2.sim.xml_writer import write_export

PROF, P = UserProfile(), Params()


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@pytest.fixture(scope="module")
def sim():
    return simulate(SimConfig(seed=3, days=90))


@pytest.fixture(scope="module")
def days(sim):
    return build_daily(sim.samples, sim.workouts, PROF, P, sim.subjective)[0]


def test_xml_round_trip_equals_direct(sim, tmp_path_factory):
    d = tmp_path_factory.mktemp("x")
    path = d / "export.xml"
    write_export(path, sim.samples, sim.workouts)
    raw = path.read_bytes()
    s2, w2 = load_export(path)
    assert path.read_bytes() == raw                          # read-only
    assert len(s2) == len(sim.samples) and len(w2) == len(sim.workouts)
    a = build_daily(sim.samples, sim.workouts, PROF, P, sim.subjective)[0]
    b = build_daily(s2, w2, PROF, P, sim.subjective)[0]
    ra, rb = run_v02(a, PROF, P), run_v02(b, PROF, P)
    for x, y in zip(ra, rb):
        if x["recovery"]["score"] is None:
            assert y["recovery"]["score"] is None
        else:
            assert abs(x["recovery"]["score"] - y["recovery"]["score"]) < 1e-6
    zp = d / "export.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.write(path, "apple_health_export/export.xml")
    s3, w3 = load_export(zp)
    assert len(s3) == len(s2)


def test_no_lookahead_truncation_invariance(days):
    full = run_v02(days, PROF, P)
    part = run_v02(days[:60], PROF, P)
    assert _h(full[:60]) == _h(part)
    full1, part1 = run_v01(days, PROF, P), run_v01(days[:60], PROF, P)
    assert _h(full1[:60]) == _h(part1)


def test_deterministic(sim):
    a = run_v02(build_daily(sim.samples, sim.workouts, PROF, P, sim.subjective)[0], PROF, P)
    b = run_v02(build_daily(list(reversed(sim.samples)), sim.workouts, PROF, P, sim.subjective)[0], PROF, P)
    assert _h(a) == _h(b)                                   # input order does not matter


def test_exact_duplicate_injection_is_noop(sim):
    a = run_v02(build_daily(sim.samples, sim.workouts, PROF, P, sim.subjective)[0], PROF, P)
    dup = sim.samples + sim.samples[::3]
    b = run_v02(build_daily(dup, sim.workouts, PROF, P, sim.subjective)[0], PROF, P)
    assert _h(a) == _h(b)


def test_third_party_hrv_contamination_removed():
    clean = simulate(SimConfig(seed=5, days=80, p_third_party_hrv=0.0))
    dirty = simulate(SimConfig(seed=5, days=80, p_third_party_hrv=1.0))
    rc = run_v02(build_daily(clean.samples, clean.workouts, PROF, P, clean.subjective)[0], PROF, P)
    rd = run_v02(build_daily(dirty.samples, dirty.workouts, PROF, P, dirty.subjective)[0], PROF, P)
    # NOTE: dirty sim consumes extra random numbers, so only HRV-level statistics are compared
    ln_c = [r["raw"]["ln_hrv"] for r in rc if r["raw"]["ln_hrv"] is not None]
    ln_d = [r["raw"]["ln_hrv"] for r in rd if r["raw"]["ln_hrv"] is not None]
    assert abs(sum(ln_c) / len(ln_c) - sum(ln_d) / len(ln_d)) < 0.15


def test_missing_and_empty_inputs_do_not_crash():
    assert build_daily([], [], PROF, P)[0] == []
    blank = [M.DailyInputs(day=date(2026, 1, d)) for d in range(1, 31)]
    r = run_v02(blank, PROF, P)
    assert all(x["recovery"]["score"] is None and x["recovery"]["status"] == "none" for x in r)
    r1 = run_v01(blank, PROF, P)
    assert all(x["recovery"]["score"] is None for x in r1)


def test_cold_start_statuses(days):
    r = run_v02(days, PROF, P)
    assert r[0]["recovery"]["status"] == "none"
    assert any(x["recovery"]["status"] == "provisional" for x in r[7:14])
    assert r[-1]["recovery"]["status"] in ("ok", "provisional")


def test_gap_of_two_weeks_keeps_working(days):
    holed = copy.deepcopy(days)
    for k in range(30, 44):
        holed[k] = M.DailyInputs(day=holed[k].day)
    r = run_v02(holed, PROF, P)
    assert r[-1]["recovery"]["score"] is not None


def test_params_hash_changes_with_params():
    p2 = dataclasses.replace(P, recovery=dataclasses.replace(P.recovery, w_hrv=0.5))
    assert p2.params_hash != P.params_hash
