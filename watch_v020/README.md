# watch2 v0.2.0 — 私人 Apple Watch / Apple Health 健康分析引擎

**定位**：用固定的 Python 程序算出所有数字，结果可复现、可解释、可验证；AI 只负责解读 JSON 并给出个性化建议。完全在本地运行，不联网。
**状态**：**影子模式**。v0.1（health-report skill v2.0 的算法）仍是主算法；v0.2 并行计算、并列显示，只有你确认后才会切换。

| 文档 | 内容 |
|---|---|
| [docs/ALGORITHMS.md](docs/ALGORITHMS.md) | 全部公式、阈值，以及每条设计的理由 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 实际读过源码的开源项目、许可证、采纳与不采纳的部分 |
| [docs/REFERENCES.md](docs/REFERENCES.md) | 41 条科学文献，以及每条在系统中的用途 |
| [docs/TEST_REPORT.md](docs/TEST_REPORT.md) | 70 项测试、开发集、留出集、消融实验、真实数据检验 |
| [docs/VALIDATION_PROTOCOL.md](docs/VALIDATION_PROTOCOL.md) | 验证协议与算法迭代规则（预先登记） |
| [docs/MIGRATION.md](docs/MIGRATION.md) | 新旧差异、对 v0.1 的解释性假设、切换流程 |

## 一句话结论（详见 TEST_REPORT）
在 30 名独立留出的仿真个体上，v0.2 在以下方面**显著更好**：恢复分与真实准备度和主观精力的关联、低精力日的识别、睡眠债、疲劳检出、红级疾病检出敏感度。
**没有差异的**：睡眠评分、负荷排序、红档精确率、规律性度量。
**代价**：红级误报略多（0.04 → 0.06 次/30 天）。
这些都是仿真条件下的结论；对你本人是否有效，需要至少 28 天的前瞻验证。

## 安装
```bash
cd watch_v020
python3 -m pip install -e .          # 依赖只有 numpy；Python ≥ 3.11
python3 -m pytest -q                 # 70 项测试，大约 5 秒
cp config.example.toml config.toml   # 填入年龄、性别、睡眠需求、每周计划（这个文件不会被提交）
```

## 日常使用
1. iPhone「健康」→ 头像 →「导出所有健康数据」，把 `导出.zip` 放到本机，例如 `~/health/export.zip`。
2. 生成今日报告（同时写入 v0.1 和 v0.2 的预测记录）：
   ```bash
   watch2 report --export ~/health/export.zip --config config.toml --out ~/health/out
   ```
   输出 `out/report_<日期>.md`（给人看）和 `out/report_<日期>.json`（给 AI 看，带 sha256）。
3. 每天晚上记录主观感受，这是反馈闭环的燃料：
   ```bash
   watch2 log --date 2026-12-05 --energy 4 --soreness 2 --stress 3 --rpe 7 --out ~/health/out
   ```
4. 满 28 个配对日以后验证新旧版本：`watch2 validate --out ~/health/out`
5. 满 42 天以后可以看权重提议：`watch2 propose --export ... --out ...`。只是提议，不会自动生效。
6. 仿真回测（不需要个人数据）：`watch2 backtest-sim --set dev --n 20`

## 与 AI（health-report skill）配合
AI 读取 `report_<日期>.json`，里面已经有基线（中位数/尺度/n/状态）、z 值、恢复分量、睡眠债、SRI、TRIMP/ATL/CTL/ACWR、异常原因、疲劳状态、今日目标、置信度问题、v0.1 影子结果，以及 `ai_instructions`。AI 只做解读和建议，不重新计算。
本次**没有修改** health-report skill；接入方式写在 MIGRATION.md 第 5 节，需要你确认后再做。

## 隐私与安全
- 不联网：包内没有任何网络模块（有测试检查）。
- 原始数据只读：读取导出文件前后做 SHA-256 校验，不一致就中止；只写 `--out` 目录。
- 账本只追加：`predictions.jsonl` 和 `outcomes.jsonl` 都不改写旧行；修正时追加新行。
- 仓库里没有个人数据：`.gitignore` 排除了 `*.xml/*.zip/*.jsonl/*.csv/config.toml/out/data`；测试和回测全部使用合成数据。
- 注意：`qdup424-maker/awake` 目前是**公开**仓库。代码本身不含个人信息，但请不要把导出文件或 `out/` 提交进来；如果需要，可以把仓库改为私有。

## 数据要求与冷启动
- 有效天数 < 7：只描述、不打分；7–13 天：试算；≥ 14 天：正式打分；基线最多用 60 天。
- Watch 数据积累不足 14 晚时，**两个版本都不会正式打分**；尽量每晚戴表睡觉。
- 缺失数据：缺失的夜晚不加睡眠债，也不算进 SRI 的配对；恢复分量缺失时，对剩余分量的权重重新归一；HRV 和 RHR 都缺失时不出分。

## 目录
```
watch2/            核心包（ingest/ 数据层；engine.py v0.2；legacy_v010.py v0.1 参考；sim/ 仿真）
tests/             70 项单元/边界/不变性/隐私测试
scripts/           run_validation.py（开发集/留出集）、dev_experiments.py、ablation_dedup.py、
                   real_data_check.py、make_test_report.py
docs/              文档与全部结果 JSON（FREEZE.json 记录冻结哈希）
```

## 已知局限
- 没有找到 `Watch.py v0.1.0`，v0.1 是按 skill 文字规范写的参考实现（见 MIGRATION.md 第 2 节）。
- 仿真结论依赖生成模型；能下载的真实数据只有 2 名无标签受试者。
- 动态训练目标只验证了逻辑，还没有结局证据。
- 力量训练的负荷依赖 RPE（或 watchOS 11 训练记录里的 Effort 评分）；没有 RPE 时，心率会低估力量训练的负荷，报告会标"approximation"。
- 不做诊断。异常提示只是生理偏离基线的提醒。
