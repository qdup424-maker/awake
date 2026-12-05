"""Deterministic report payload for the AI layer + a short human-readable summary.

The AI (e.g. the health-report skill) receives ``build_payload`` JSON: every
number already computed, with baselines, z-scores, data-quality issues and the
v0.1 shadow result. The AI's job is interpretation and advice, not arithmetic.
"""
from __future__ import annotations

import hashlib
import json


def _r(x, nd=1):
    return None if x is None else round(x, nd)


def build_payload(v2: dict, v1: dict | None, ingest_report: dict | None = None) -> dict:
    payload = {
        "schema": "watch2.report/1",
        "date": v2["date"],
        "engine": {"version": v2["version"], "params_hash": v2["params_hash"], "mode": "shadow (v0.1 remains primary)"},
        "v02": v2,
        "v01_shadow": v1,
        "ingest": ingest_report or {},
        "ai_instructions": [
            "Use only numbers present here; do not recompute.",
            "Label causes as hypotheses; no diagnosis.",
            "If anomaly.level is red, put it first and suggest medical advice when symptoms exist.",
            "State confidence and the issues listed under confidence.issues.",
            "Recovery/sleep scores are relative to the user's own history, not population norms.",
        ],
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    payload["sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def markdown(v2: dict, v1: dict | None) -> str:
    rec, sl, ld, an, ft, tg = v2["recovery"], v2["sleep"], v2["load"], v2["anomaly"], v2["fatigue"], v2["target"]
    lines = [f"# watch2 v{v2['version']} · {v2['date']} (params {v2['params_hash']})", ""]
    if an["level"] == "red":
        lines += [f"**⚠ 生理异常提示（非诊断）**: {', '.join(an['reasons'])}", ""]
    lines += [
        f"- 恢复: {_r(rec['score'])}% ({rec['zone'] or '未定档'}, {rec['status']})"
        + (f" · v0.1 影子: {_r(v1['recovery']['score'])}% ({v1['recovery']['zone']})" if v1 else ""),
        f"- 睡眠: 实睡 {_r(v2['raw']['tst_min'],0)} 分 / 需求 {_r(sl['need_min'],0)} · 睡眠债 {_r(sl['debt_min'],0)} 分 · "
        f"SRI {_r(sl['sri'])} · 评分 {_r(sl['score'])}",
        f"- 负荷: 当天 {_r(ld['day_load'])} TRIMP · ATL {_r(ld['atl_morning'])} / CTL {_r(ld['ctl_morning'])} · "
        f"ACWR {_r(ld['acwr_morning'],2)}",
        f"- HRV 7 天: {v2['hrv_trend']['band'] or '—'} · 疲劳趋势: {ft['state']}",
        f"- 异常: {an['level'] or '基线建立中'} {' '.join(an['reasons'])}",
        f"- 今日目标: {tg['mode']} · TRIMP {tuple(_r(x,0) for x in tg['trimp_range']) if tg['trimp_range'] else '—'} · "
        f"{'; '.join(tg['reasons'])}",
        f"- 可信度: {v2['confidence']['level']} {v2['confidence']['issues']}",
    ]
    return "\n".join(lines)
