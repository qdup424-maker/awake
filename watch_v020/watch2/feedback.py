"""Training-feedback loop, prediction verification and the algorithm-iteration rule.

Files (all inside the user's own output directory, append-only):
  predictions.jsonl  one line per (date, version, params_hash): what was predicted
  outcomes.jsonl     one line per date: what actually happened (energy, soreness,
                     stress 1-5; RPE 1-10; performance note)
The raw Apple Health export / health ledger is never written to.

Iteration rule (pre-registered, see docs/VALIDATION_PROTOCOL.md):
  * no claim before n >= 28 paired days;
  * a candidate (new weights or version) replaces the current one only if its
    out-of-sample Spearman with next-day energy is higher and the moving-block
    bootstrap 95 % CI of the paired difference excludes 0;
  * the replacement is only *proposed*; the user must confirm it.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np

from .stats import auc, block_bootstrap_ci, mean, spearman

MIN_PAIRED_DAYS = 28


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _append(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def predicted_energy_band(zone: str | None) -> str | None:
    return {"green": ">=4", "yellow": "3", "red": "<=2"}.get(zone or "", None)


def record_prediction(path: str | Path, res: dict, version_tag: str | None = None) -> bool:
    """Idempotent: an entry with the same (date, version, params_hash) is not duplicated."""
    path = Path(path)
    rec = res.get("recovery", {})
    entry = {
        "date": res["date"], "version": version_tag or res.get("version"),
        "params_hash": res.get("params_hash", "-"),
        "recovery": rec.get("score"), "zone": rec.get("zone"), "status": rec.get("status"),
        "predicted_energy": predicted_energy_band(rec.get("zone")),
        "target_mode": (res.get("target") or {}).get("mode"),
        "components": rec.get("components"),
    }
    for e in _read_jsonl(path):
        if (e["date"], e["version"], e["params_hash"]) == (entry["date"], entry["version"], entry["params_hash"]):
            return False
    _append(path, entry)
    return True


def record_outcome(path: str | Path, day: date | str, **values) -> dict:
    allowed = {"energy": (1, 5), "soreness": (1, 5), "stress": (1, 5), "rpe": (1, 10)}
    entry = {"date": str(day)}
    for k, v in values.items():
        if v is None:
            continue
        if k in allowed:
            lo, hi = allowed[k]
            v = float(v)
            if not lo <= v <= hi:
                raise ValueError(f"{k}={v} outside {lo}-{hi}")
        entry[k] = v
    _append(Path(path), entry)
    return entry


def load_outcomes(path: str | Path) -> dict[str, dict]:
    """Latest value per date and field wins (corrections are appended, never edited)."""
    merged: dict[str, dict] = {}
    for e in _read_jsonl(Path(path)):
        merged.setdefault(e["date"], {}).update({k: v for k, v in e.items() if k != "date"})
    return merged


def validate(pred_path: str | Path, out_path: str | Path) -> dict:
    preds = _read_jsonl(Path(pred_path))
    outs = load_outcomes(out_path)
    by_ver: dict[str, dict[str, dict]] = {}
    for p in preds:
        by_ver.setdefault(p["version"], {})[p["date"]] = p
    report = {"versions": {}, "min_paired_days": MIN_PAIRED_DAYS}
    for ver, pm in by_ver.items():
        dates = sorted(d for d in pm if d in outs and "energy" in outs[d] and pm[d]["recovery"] is not None)
        sc = [pm[d]["recovery"] for d in dates]
        en = [outs[d]["energy"] for d in dates]
        zones = {}
        for z in ("red", "yellow", "green"):
            vals = [outs[d]["energy"] for d in dates if pm[d]["zone"] == z]
            zones[z] = {"n": len(vals), "mean_energy": mean(vals)}
        report["versions"][ver] = {
            "n": len(dates), "spearman_energy": spearman(sc, en),
            "auc_low_energy": auc([-s for s in sc], [1.0 if e <= 2 else 0.0 for e in en]),
            "energy_by_zone": zones,
            "sufficient": len(dates) >= MIN_PAIRED_DAYS,
        }
    vers = sorted(by_ver)
    if len(vers) >= 2:
        a, b = vers[0], vers[-1]
        common = sorted(set(by_ver[a]) & set(by_ver[b]) & {d for d in outs if "energy" in outs[d]})
        common = [d for d in common if by_ver[a][d]["recovery"] is not None and by_ver[b][d]["recovery"] is not None]
        rows = [(by_ver[a][d]["recovery"], by_ver[b][d]["recovery"], outs[d]["energy"]) for d in common]

        def diff(rs):
            ra = spearman([r[0] for r in rs], [r[2] for r in rs])
            rb = spearman([r[1] for r in rs], [r[2] for r in rs])
            return None if ra is None or rb is None else rb - ra
        d0 = diff(rows) if len(rows) >= 3 else None
        ci = block_bootstrap_ci(diff, rows, block=7, n_boot=1000, seed=7) if len(rows) >= MIN_PAIRED_DAYS else (None, None)
        if len(rows) < MIN_PAIRED_DAYS:
            verdict = f"insufficient data ({len(rows)}/{MIN_PAIRED_DAYS} paired days)"
        elif ci[0] is not None and ci[0] > 0:
            verdict = f"{b} better than {a} (CI excludes 0) -> may PROPOSE switch; user must confirm"
        elif ci[1] is not None and ci[1] < 0:
            verdict = f"{a} better than {b}"
        else:
            verdict = "no significant difference -> keep current version"
        report["comparison"] = {"a": a, "b": b, "n": len(rows), "rho_diff_b_minus_a": d0, "ci95": ci, "verdict": verdict}
    return report


def propose_weights(results: list[dict], outcomes: dict[str, dict], keys=("hrv", "rhr", "resp", "sleep", "sleep_hr"),
                    ridge: float = 5.0, min_train: int = 28) -> dict:
    """Leave-future-out ridge regression of same-day energy on recovery components.

    Expanding window: fit on days [0, t), predict day t. Compares the out-of-sample
    Spearman of the fitted combination with the current composite. Only a
    PROPOSAL is returned; nothing is changed.
    """
    rows = []
    for r in results:
        e = outcomes.get(r["date"], {}).get("energy")
        comps = (r.get("recovery") or {}).get("components") or {}
        if e is None or r["recovery"].get("composite") is None:
            continue
        rows.append(([comps.get(k, 0.0) for k in keys], e, r["recovery"]["composite"]))
    if len(rows) < min_train + 14:
        return {"status": "insufficient", "n": len(rows), "needed": min_train + 14}
    preds, cur, ys = [], [], []
    for t in range(min_train, len(rows)):
        X = np.array([r[0] for r in rows[:t]]); y = np.array([r[1] for r in rows[:t]])
        Xc = X - X.mean(0); yc = y - y.mean()
        w = np.linalg.solve(Xc.T @ Xc + ridge * np.eye(len(keys)), Xc.T @ yc)
        preds.append(float(np.array(rows[t][0]) @ w)); cur.append(rows[t][2]); ys.append(rows[t][1])
    rho_new, rho_cur = spearman(preds, ys), spearman(cur, ys)
    data = list(zip(preds, cur, ys))

    def d(rs):
        a = spearman([r[0] for r in rs], [r[2] for r in rs]); b = spearman([r[1] for r in rs], [r[2] for r in rs])
        return None if a is None or b is None else a - b
    ci = block_bootstrap_ci(d, data, block=7, n_boot=1000, seed=11)
    X = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
    Xc = X - X.mean(0)
    w_all = np.linalg.solve(Xc.T @ Xc + ridge * np.eye(len(keys)), Xc.T @ (y - y.mean()))
    pos = np.clip(w_all, 0, None)
    norm = {k: (float(v / pos.sum()) if pos.sum() > 0 else None) for k, v in zip(keys, pos)}
    adopt = ci[0] is not None and ci[0] > 0
    return {"status": "propose" if adopt else "keep_current", "n_oos": len(ys), "rho_candidate_oos": rho_new,
            "rho_current_oos": rho_cur, "ci95_diff": ci, "candidate_weights_normalised": norm,
            "note": "Proposal only. Apply by editing config.toml [params.recovery] after you confirm."}
