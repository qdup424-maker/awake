import ast
import json
from pathlib import Path

import pytest

from watch2 import feedback as FB

PKG = Path(__file__).resolve().parents[1] / "watch2"


def test_no_network_imports_in_package():
    banned = {"socket", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib", "smtplib"}
    for f in PKG.rglob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            assert not (set(names) & banned), f"{f} imports network module {names}"


def test_prediction_ledger_idempotent_append_only(tmp_path):
    p = tmp_path / "predictions.jsonl"
    res = {"date": "2026-12-05", "version": "0.2.0", "params_hash": "abc",
           "recovery": {"score": 70.0, "zone": "green", "status": "ok", "components": {}}, "target": {"mode": "hard_ok"}}
    assert FB.record_prediction(p, res) is True
    first = p.read_text()
    assert FB.record_prediction(p, res) is False
    assert p.read_text() == first
    res2 = dict(res, date="2026-12-06")
    FB.record_prediction(p, res2)
    assert p.read_text().startswith(first)


def test_outcome_validation_and_corrections(tmp_path):
    p = tmp_path / "outcomes.jsonl"
    FB.record_outcome(p, "2026-12-05", energy=3, stress=2)
    FB.record_outcome(p, "2026-12-05", energy=4)       # correction appended
    assert FB.load_outcomes(p)["2026-12-05"] == {"energy": 4.0, "stress": 2.0}
    with pytest.raises(ValueError):
        FB.record_outcome(p, "2026-12-05", energy=7)


def test_validate_requires_minimum_days(tmp_path):
    pp, po = tmp_path / "p.jsonl", tmp_path / "o.jsonl"
    for d in range(1, 11):
        day = f"2026-01-{d:02d}"
        for ver, sc in (("0.1.0-ref", 40 + d), ("0.2.0", 30 + 2 * d)):
            FB.record_prediction(pp, {"date": day, "version": ver, "params_hash": "h",
                                      "recovery": {"score": sc, "zone": "yellow", "status": "ok"}, "target": {}})
        FB.record_outcome(po, day, energy=1 + d % 5)
    rep = FB.validate(pp, po)
    assert "insufficient" in rep["comparison"]["verdict"]
    assert rep["versions"]["0.2.0"]["n"] == 10 and not rep["versions"]["0.2.0"]["sufficient"]


def test_propose_weights_insufficient_then_runs():
    assert FB.propose_weights([], {})["status"] == "insufficient"
    import random
    rng = random.Random(0)
    res, outs = [], {}
    for k in range(80):
        h, r = rng.gauss(0, 1), rng.gauss(0, 1)
        d = f"d{k}"
        res.append({"date": d, "recovery": {"composite": 0.5 * h + 0.5 * r, "components": {"hrv": h, "rhr": r}}})
        outs[d] = {"energy": 3 + h + 0.1 * rng.gauss(0, 1)}
    out = FB.propose_weights(res, outs)
    assert out["status"] in ("propose", "keep_current")
    assert out["candidate_weights_normalised"]["hrv"] > out["candidate_weights_normalised"]["rhr"]
