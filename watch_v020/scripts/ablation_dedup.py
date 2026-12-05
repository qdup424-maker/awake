"""Ablation: how much does source de-duplication matter? (does not modify frozen code)

Same simulated persons with a third-party HRV app writing every 5 min on 100 %
of nights and iPhone steps overlapping the Watch. Compares v0.2 recovery and
steps with de-dup ON vs OFF (dedup functions monkey-patched to identity).
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch2.config import Params, UserProfile
from watch2.engine import run_v02
from watch2.ingest import daily as D, dedup as DD
from watch2.sim.simulator import SimConfig, simulate
from watch2.stats import spearman, mean

P, prof = Params(), UserProfile()
orig = DD.dedup_all
rows = []
for seed in range(1, 11):
    sim = simulate(SimConfig(seed=seed, p_third_party_hrv=1.0))
    tm = {t["date"]: t for t in sim.truth}
    res = {}
    for mode in ("on", "off"):
        D.dedup.dedup_all = orig if mode == "on" else (lambda s, pr, tz: (sorted(s), {}))
        days, _ = D.build_daily(sim.samples, sim.workouts, prof, P, sim.subjective)
        r = run_v02(days, prof, P)
        ok = [i for i, x in enumerate(r) if x["recovery"]["status"] != "none"]
        res[mode] = {
            "rho_readiness": spearman([r[i]["recovery"]["score"] for i in ok], [tm[days[i].day]["readiness"] for i in ok]),
            "steps_mean": mean([d.steps for d in days if d.steps]),
        }
    D.dedup.dedup_all = orig
    rows.append(res)
out = {k: {m: mean([r[k][m] for r in rows]) for m in ("rho_readiness", "steps_mean")} for k in ("on", "off")}
out["n_persons"] = len(rows)
print(json.dumps(out, indent=1))
Path(__file__).resolve().parents[1].joinpath("docs", "ablation_dedup.json").write_text(json.dumps(out, indent=1))
