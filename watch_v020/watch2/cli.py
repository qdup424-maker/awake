"""Command line interface. Everything runs locally; no network access.

  watch2 report   --export export.zip [--date YYYY-MM-DD] [--out DIR] [--config config.toml]
  watch2 log      --date YYYY-MM-DD --energy 4 --soreness 2 --stress 3 [--rpe 7] [--out DIR]
  watch2 validate [--out DIR]
  watch2 propose  --export export.zip [--out DIR]
  watch2 backtest-sim [--set dev|holdout] [--n 20]

Writes ONLY inside --out (default ./out): report_<date>.json/.md,
predictions.jsonl, outcomes.jsonl. The export file is opened read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from . import __version__
from .config import load_config
from .engine import run_v02
from .feedback import load_outcomes, propose_weights, record_outcome, record_prediction, validate
from .ingest.apple_xml import load_export
from .ingest.daily import build_daily
from .legacy_v010 import run_v01
from .report import build_payload, markdown


def _jsonable(x):
    if isinstance(x, float):
        return round(x, 4)
    return str(x)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pipeline(args):
    prof, params = load_config(args.config)
    out = Path(args.out)
    subj = {}
    for d, v in load_outcomes(out / "outcomes.jsonl").items():
        subj[date.fromisoformat(d)] = v
    src = Path(args.export)
    before = _sha256(src)
    samples, workouts = load_export(src)
    days, rep = build_daily(samples, workouts, prof, params, subj)
    after = _sha256(src)
    if before != after:                       # paranoia: the raw ledger must be untouched
        raise RuntimeError("export file changed during read — aborting")
    rep["export_sha256"] = before
    return prof, params, days, rep


def cmd_report(args):
    prof, params, days, rep = _pipeline(args)
    if not days:
        print("no usable data"); return 1
    v2, v1 = run_v02(days, prof, params), run_v01(days, prof, params)
    idx = len(days) - 1
    if args.date:
        idx = next(i for i, d in enumerate(days) if d.day.isoformat() == args.date)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    payload = build_payload(v2[idx], v1[idx], rep)
    (out / f"report_{v2[idx]['date']}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=_jsonable))
    md = markdown(v2[idx], v1[idx])
    (out / f"report_{v2[idx]['date']}.md").write_text(md)
    if not args.no_ledger:
        record_prediction(out / "predictions.jsonl", v2[idx])
        record_prediction(out / "predictions.jsonl", v1[idx] | {"params_hash": "v0.1-ref"}, "0.1.0-ref")
    print(md)
    return 0


def cmd_log(args):
    e = record_outcome(Path(args.out) / "outcomes.jsonl", args.date, energy=args.energy, soreness=args.soreness,
                       stress=args.stress, rpe=args.rpe)
    print("logged", e)
    return 0


def cmd_validate(args):
    out = Path(args.out)
    print(json.dumps(validate(out / "predictions.jsonl", out / "outcomes.jsonl"), indent=1, default=_jsonable, ensure_ascii=False))
    return 0


def cmd_propose(args):
    prof, params, days, rep = _pipeline(args)
    v2 = run_v02(days, prof, params)
    print(json.dumps(propose_weights(v2, load_outcomes(Path(args.out) / "outcomes.jsonl")), indent=1, default=_jsonable))
    return 0


def cmd_backtest(args):
    from .backtest import run_set
    seeds = range(1, args.n + 1) if args.set == "dev" else range(1001, 1001 + args.n)
    rows, summary = run_set(args.set, seeds)
    print(json.dumps(summary, indent=1, default=_jsonable))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="watch2", description=f"watch2 v{__version__} (local, shadow mode)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "propose"):
        p = sub.add_parser(name)
        p.add_argument("--export", required=True)
        p.add_argument("--config", default=None)
        p.add_argument("--out", default="out")
        p.add_argument("--date", default=None)
        p.add_argument("--no-ledger", action="store_true")
    p = sub.add_parser("log")
    p.add_argument("--date", required=True)
    for k in ("energy", "soreness", "stress", "rpe"):
        p.add_argument(f"--{k}", type=float, default=None)
    p.add_argument("--out", default="out")
    p = sub.add_parser("validate"); p.add_argument("--out", default="out")
    p = sub.add_parser("backtest-sim"); p.add_argument("--set", default="dev", choices=["dev", "holdout"]); p.add_argument("--n", type=int, default=20)
    args = ap.parse_args(argv)
    return {"report": cmd_report, "log": cmd_log, "validate": cmd_validate, "propose": cmd_propose,
            "backtest-sim": cmd_backtest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
