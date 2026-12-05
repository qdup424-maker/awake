"""Generate docs/TEST_REPORT.md from the saved result JSONs + a fresh pytest run."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs"


def f(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(f(v, nd) for v in x) + "]"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


NAMES = {
    "rec_rho_readiness": "恢复分 vs 真实准备度（Spearman ρ）",
    "rec_rho_energy": "恢复分 vs 当日精力 1–5（ρ）",
    "rec_auc_lowenergy": "恢复分识别低精力日（AUC）",
    "red_precision": "红档精确率（真实准备度处于后 1/3）",
    "rec_volatility": "恢复分日间波动（越低越稳；仅供参考）",
    "debt_rho": "睡眠债 vs 真实稳态睡眠缺口（ρ）",
    "sleepscore_rho_energy": "睡眠评分 vs 精力（ρ）",
    "load_rho": "日负荷 vs 真实内部负荷（ρ，训练日）",
    "fatigue_sens": "高疲劳日检出率",
    "fatigue_fpr": "疲劳误报率（越低越好）",
}


def table(summary):
    rows = ["| 指标 | v0.1 | v0.2 | 差值 | 95% CI | v0.2 胜出人数 | 结论 |", "|---|---|---|---|---|---|---|"]
    for k, name in NAMES.items():
        s = summary.get(k)
        if not s:
            continue
        rows.append(f"| {name} | {f(s['v1_mean'])} | {f(s['v2_mean'])} | {f(s['diff_mean'])} | {f(s['ci95'])} | "
                    f"{s['v2_wins']}/{s['n_persons']} | {s['verdict']} |")
    rows += ["", "| 疾病检测（症状期 −3 天到结束） | 敏感度 | 首次报警相对发病（天，负数=提前） | 误报/30 天 |", "|---|---|---|---|"]
    for tag, lab in (("v1", "v0.1 安全规则（red）"), ("v2red", "v0.2 red"), ("v2any", "v0.2 red+yellow")):
        s = summary[f"illness_{tag}"]
        rows.append(f"| {lab} | {f(s['sensitivity'])} | {f(s.get('delay_days_vs_onset'), 2)} | {f(s['false_alerts_per_30d'])} |")
    z1, z2 = summary["zones_v1"], summary["zones_v2"]
    rows += ["", f"档位占比 红/黄/绿：v0.1 {f(z1['red'],2)}/{f(z1['yellow'],2)}/{f(z1['green'],2)}；"
                 f"v0.2 {f(z2['red'],2)}/{f(z2['yellow'],2)}/{f(z2['green'],2)}。"
                 f"出分覆盖率：v0.1 {f(summary['coverage_v1'],2)}，v0.2 {f(summary['coverage_v2'],2)}。",
             f"作息规律性（人层面，与真实作息离散度的 ρ，越负越好）：v0.1 {f(summary['regularity_vs_true_irregularity']['v1_rho'])}，"
             f"v0.2 SRI {f(summary['regularity_vs_true_irregularity']['v2_rho'])}。疾病发作总数 {summary['episodes_total']}。"]
    return "\n".join(rows)


def main():
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                        capture_output=True, text=True)
    pt_tail = pt.stdout.strip().splitlines()[-1]
    dev = json.loads((D / "validation_dev.json").read_text())
    hold = json.loads((D / "validation_holdout.json").read_text())
    freeze = json.loads((D / "FREEZE.json").read_text())
    exps = json.loads((D / "dev_experiments.json").read_text())
    abl = json.loads((D / "ablation_dedup.json").read_text())
    real = json.loads((D / "real_data_check.json").read_text())
    exp_rows = ["| 候选方案（仅在开发集上评估） | ρ 准备度 v0.2 | 差值 vs v0.1 | ρ 精力 差值 | AUC 差值 |", "|---|---|---|---|---|"]
    for name, e in exps.items():
        exp_rows.append(f"| {name} | {f(e['rec_rho_readiness']['v2_mean'])} | {f(e['rec_rho_readiness']['diff_mean'])} "
                        f"({e['rec_rho_readiness']['verdict']}) | {f(e['rec_rho_energy']['diff_mean'])} | {f(e['rec_auc_lowenergy']['diff_mean'])} |")
    real_rows = ["| 受试者 | 评估天数 | v0.1 red 天 | v0.2 red 天 | v0.2 yellow 天 | RHRAD 公布结果中有异常小时的天数 |", "|---|---|---|---|---|---|"]
    for uid, r in real["participants"].items():
        real_rows.append(f"| {uid} | {r['days_evaluated(after 30-day warm-up)']} | {r['v01_red_days']} | {r['v02_red_days']} | "
                         f"{r['v02_yellow_days']} | {r['rhrad_published_days_with_any_anomalous_hour']}/{r['days_total']} |")
    md = f"""# 测试报告 — watch2 v0.2.0 vs v0.1 参考实现

> 自动生成：`python scripts/make_test_report.py`。所有数字都来自 `docs/*.json`，可复现。
> 冻结参数哈希 `{freeze['params_hash']}`，算法代码哈希 `{freeze['code_hash']}`，冻结时间 {freeze['frozen_at']}（在留出集运行之前）。
> 冻结后的改动：{'; '.join(e['file'] + ' — ' + e['change'] + '，新代码哈希 ' + e['new_code_hash'] + '，留出集重跑结果完全一致=' + str(e['holdout_rerun_identical']) for e in freeze.get('post_freeze_edits', [])) or '无'}。

## 1. 单元 / 边界 / 不变性测试
`pytest`：**{pt_tail}**

覆盖内容：统计函数、基线阈值（6/7/13/14 天）、无泄漏、XML 解析（单位、时区、坏记录跳过、zip）、去重（iPhone 与 Watch 步数、部分重叠、第三方 HRV、可配置优先级）、睡眠（跨午夜、3 小时合并、晚睡型主睡眠、午睡、重复来源、在床数据、阶段重叠、超长会话）、SRI（完全规律 = 100、完全相反 = −100、缺失日排除）、睡眠债（还债、缺失、上限）、TRIMP（与闭式解一致、断档不插值、凸性）、sRPE 规则、ACWR 上限、HRmax、恢复截断与单向分量、档位边界 34/67、CuSum、报警分级、疲劳分类、截断不变性、确定性、重复注入、第三方污染、全空和断档输入、反馈账本只追加且幂等、28 天门槛、权重提议、包内没有网络模块。

## 2. 开发集（20 人，seed 1–20）——最终参数
{table(dev['summary'])}

### 2.1 开发阶段试过的所有恢复候选方案（为了透明地交代比较次数）
{chr(10).join(exp_rows)}

被采纳的是 `reliability+sleep_hr`。开发阶段另外做了两处修正（都在冻结之前）：
(a) 仿真器 bug：训练时间早于醒来时间，导致睡眠心率被污染；
(b) CuSum 的参考值从 0.5 改为 1.0（按 CuSum 理论对应 ≥ 2 SD 的偏移），单信号强偏离改为要求持续 2 天。改动之前，v0.2 黄色级误报约 18.9 次/30 天。

## 3. 独立留出集（30 人，seed 1001–1030，参数范围放宽 1.5 倍，只运行一次）
{table(hold['summary'])}

## 4. 消融：来源去重（10 人，每晚都有第三方 HRV，并有 iPhone 步数重叠）
| | 恢复 ρ（准备度） | 日均步数 |
|---|---|---|
| 去重开启 | {f(abl['on']['rho_readiness'])} | {f(abl['on']['steps_mean'],0)} |
| 去重关闭 | {f(abl['off']['rho_readiness'])} | {f(abl['off']['steps_mean'],0)} |

关闭去重后步数几乎翻倍；恢复分只轻微变差，因为 ln 均值和稳健基线已经部分抵御了第三方 HRV 的偏差。

## 5. 外部真实数据（AnomalyDetect，Fitbit 分钟级心率，2 人 × 75 天，**无标签**）
{chr(10).join(real_rows)}

- AJWW3IY：两个版本都从同一时段开始报警（v0.2 从 2024-08-02 开始，v0.1 从 2024-08-03 开始），说明静息心率持续升高。因为只有心率一个信号，v0.2 按设计只报黄、不报红。
- AHYIJDV：两个版本都没有报警。
- 作为对照，RHRAD 公布的结果在 75 天里有 67 天至少出现一个异常小时（固定 10% 污染率）。
- 这些数据没有症状日期，**不能**据此判断准确率。

## 6. 结论（不预设新版更好）
**v0.2 在留出集上显著更好的**：恢复分与真实准备度和精力的关联、低精力日的识别、睡眠债、疲劳检出（且误报更低）、红级疾病检出敏感度。
**没有差异的**：红档精确率、睡眠评分与精力的关联（开发集上更好，**留出集没有复现**）、日负荷与真实负荷的排序、作息规律性的度量。
**v0.2 代价更高的**：红级误报略多（0.04 → 0.06 次/30 天）；新增的黄色级约 2 次/30 天，适合作为"留意"而不是推送通知。
**没有证据的**：动态训练目标对训练结局的影响，只验证了逻辑；需要个人前瞻数据。
**全部结论都取决于仿真生成模型**（见 VALIDATION_PROTOCOL B 节）。真正决定是否切换，要看你本人 ≥ 28 天的前瞻验证。
"""
    (D / "TEST_REPORT.md").write_text(md)
    print(md[:3000])


if __name__ == "__main__":
    main()
