"""Recovery/anomaly variants evaluated on the DEV set only (seeds 1..20).

Every variant tried is listed here and its result written to
docs/dev_experiments.json, so the number of comparisons is transparent.
"""
import json, sys, dataclasses
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch2.config import Params, RecoveryParams
from watch2.backtest import run_set

R = RecoveryParams()
VARIANTS = {
    "v02_default": {},
    "symmetric": {"one_sided": False},
    "raw_sdnn": {"hrv_log": False},
    "reliability": {"hrv_reliability": True},
    "w_v01_like": {"w_hrv": 0.5, "w_rhr": 0.25, "w_resp": 0.10, "w_sleep": 0.15},
    "plus_sleep_hr": {"w_sleep_hr": 0.15},
    "reliability+sleep_hr": {"hrv_reliability": True, "w_sleep_hr": 0.15},
}
KEYS = ["rec_rho_readiness", "rec_rho_energy", "rec_auc_lowenergy", "red_precision"]
out = {}
seeds = range(1, int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 21)
for name, ov in VARIANTS.items():
    p = dataclasses.replace(Params(), recovery=dataclasses.replace(R, **ov))
    rows, s = run_set("dev", seeds, p)
    out[name] = {k: {kk: s[k][kk] for kk in ("v1_mean", "v2_mean", "diff_mean", "ci95", "verdict")} for k in KEYS}
    out[name]["illness"] = {t: s[f"illness_{t}"] for t in ("v1", "v2red", "v2any")}
    print(name, {k: (round(out[name][k]["v2_mean"], 3), round(out[name][k]["diff_mean"], 3), out[name][k]["verdict"]) for k in KEYS}, flush=True)
Path(__file__).resolve().parents[1].joinpath("docs", "dev_experiments.json").write_text(
    json.dumps(out, indent=1, default=lambda x: round(x, 4) if isinstance(x, float) else str(x)))
print(json.dumps({k: out["v02_default"]["illness"]} for k in [0]) if False else out["v02_default"]["illness"])
