"""External real-data check on the Stanford AnomalyDetect sample data (MIT licence).

Data: minute-level heart rate + steps of 2 participants from Mishra et al. 2020
(Fitbit, dates anonymised, NO symptom labels in the repo). Because there are no
labels this is NOT an accuracy test. It measures, on real physiological noise:
  * alert burden (alert days per 30 days) of v0.1 safety rule vs v0.2 levels,
  * how many days the published RHRAD output flags (fixed 10 % contamination).

Usage: python scripts/real_data_check.py /path/to/AnomalyDetect  [> docs/real_data_check.json]
The data are read from the clone and never copied into this repository.
"""
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch2 import models as M  # noqa: E402
from watch2.config import Params, UserProfile  # noqa: E402
from watch2.engine import run_v02  # noqa: E402
from watch2.legacy_v010 import run_v01  # noqa: E402
from watch2.stats import median  # noqa: E402


def load(repo: Path, uid: str):
    steps = {}
    with open(repo / "data" / f"{uid}_steps.csv") as fh:
        for r in csv.DictReader(fh):
            steps[r["datetime"][:16]] = float(r["steps"])
    hr_min = defaultdict(list)
    with open(repo / "data" / f"{uid}_hr.csv") as fh:
        for r in csv.DictReader(fh):
            hr_min[r["datetime"][:16]].append(float(r["heartrate"]))
    return steps, hr_min


def daily_inputs(steps, hr_min):
    # Mishra 2020 RHR definition: HR in minutes with zero steps in the preceding 12 min
    keys = sorted(hr_min)
    rest_day, rest_night = defaultdict(list), defaultdict(list)
    for k in keys:
        t = datetime.strptime(k, "%Y-%m-%d %H:%M")
        ok = True
        for back in range(12):
            kk = (t.replace(second=0) - __import__("datetime").timedelta(minutes=back)).strftime("%Y-%m-%d %H:%M")
            if steps.get(kk, 0) > 0:
                ok = False
                break
        if not ok:
            continue
        v = sum(hr_min[k]) / len(hr_min[k])
        rest_day[t.date()].append(v)
        if t.hour < 6:
            rest_night[t.date()].append(v)
    out = []
    for d in sorted(rest_day):
        di = M.DailyInputs(day=d)
        if len(rest_day[d]) >= 60:
            di.rhr = round(median(rest_day[d]))       # Apple-like integer daily RHR
        if len(rest_night[d]) >= 60:
            di.sleep_hr_median = median(rest_night[d])
        di.worn = True
        out.append(di)
    return out


def main():
    repo = Path(sys.argv[1])
    prof, P = UserProfile(), Params()
    report = {"source": "github.com/gireeshkbogu/AnomalyDetect (MIT), Mishra et al. 2020", "participants": {}}
    for uid in ("AHYIJDV", "AJWW3IY"):
        days = daily_inputs(*load(repo, uid))
        v1, v2 = run_v01(days, prof, P), run_v02(days, prof, P)
        scored = [i for i in range(len(days)) if i >= 30]
        n = len(scored)
        cnt = lambda res, lv: sum(1 for i in scored if res[i]["anomaly"]["level"] in lv)
        rhrad_days = set()
        with open(repo / "results" / "rhrad_offline" / f"RHRAD_anomalies_{uid}.csv") as fh:
            for r in csv.DictReader(fh):
                rhrad_days.add(r["datetime"][:10])
        report["participants"][uid] = {
            "days_total": len(days), "days_evaluated(after 30-day warm-up)": n,
            "days_with_rhr": sum(1 for d in days if d.rhr is not None),
            "v01_red_days": cnt(v1, ("red",)), "v02_red_days": cnt(v2, ("red",)),
            "v02_yellow_days": cnt(v2, ("yellow",)),
            "v01_red_per30d": 30 * cnt(v1, ("red",)) / n, "v02_red_per30d": 30 * cnt(v2, ("red",)) / n,
            "v02_yellow_or_red_per30d": 30 * cnt(v2, ("red", "yellow")) / n,
            "rhrad_published_days_with_any_anomalous_hour": len(rhrad_days),
            "v02_alert_dates": [days[i].day.isoformat() for i in scored if v2[i]["anomaly"]["level"] in ("red", "yellow")],
            "v01_alert_dates": [days[i].day.isoformat() for i in scored if v1[i]["anomaly"]["level"] == "red"],
        }
    print(json.dumps(report, indent=1, default=lambda x: round(x, 3) if isinstance(x, float) else str(x)))


if __name__ == "__main__":
    main()
