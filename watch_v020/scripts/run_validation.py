"""Run DEV (20 persons) and the one-shot HOLDOUT (30 persons, wider ranges).

The holdout refuses to run if the parameter hash differs from docs/FREEZE.json
(prevents silently re-tuning on the holdout).
"""
import json, sys, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from watch2.config import Params
from watch2.backtest import run_set

DOCS = ROOT / "docs"
fmt = lambda x: round(x, 4) if isinstance(x, float) else str(x)
which = sys.argv[1] if len(sys.argv) > 1 else "both"
P = Params()
freeze = json.loads((DOCS / "FREEZE.json").read_text())
code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "watch2").rglob("*.py")))).hexdigest()[:16]
out = {}
if which in ("dev", "both"):
    t = time.time(); rows, s = run_set("dev", range(1, 21), P)
    out["dev"] = {"params_hash": P.params_hash, "n_persons": 20, "seconds": time.time() - t, "summary": s, "rows": rows}
if which in ("holdout", "both"):
    assert P.params_hash == freeze["params_hash"], "params changed after freeze: holdout refused"
    assert code_hash in freeze.get("accepted_code_hashes", [freeze["code_hash"]]), "algorithm code changed after freeze: holdout refused"
    t = time.time(); rows, s = run_set("holdout", range(1001, 1031), P)
    out["holdout"] = {"params_hash": P.params_hash, "code_hash": code_hash, "n_persons": 30,
                      "seconds": time.time() - t, "summary": s, "rows": rows}
for k, v in out.items():
    (DOCS / f"validation_{k}.json").write_text(json.dumps(v, indent=1, default=fmt, ensure_ascii=False))
    print(k, json.dumps(v["summary"], indent=1, default=fmt))
