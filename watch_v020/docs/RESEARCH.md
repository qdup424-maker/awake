# 开源项目调研记录（实际阅读源码）

调研方式：在本环境中 `git clone --depth 1` 下列仓库，直接阅读算法所在的源文件。**GPL 项目只阅读、只借鉴算法思想（算法本身不受版权保护），不复制任何代码**；MIT/BSD/Apache 项目同样是独立重写，在文档里注明来源。

| 项目 | 许可证 | 阅读的文件 | 发现 | 结论 |
|---|---|---|---|---|
| **GoldenCheetah/GoldenCheetah** | GPL-3.0 | `src/Metrics/PMCData.cpp`、`TRIMPPoints.cpp`、`Banister.cpp`、`HrvMetrics.cpp` | PMC：`lts = stress·(1−e^{−1/42}) + lts_prev·e^{−1/42}`，`sts` 用 7 天；SB = 昨天的 LTS − STS。TRIMP 用**整次训练的平均心率**套 Banister 公式（`secs/60 · x · 0.64 · e^{k·x}`，男 1.92、女 1.67）。Banister 拟合的默认 t1=50、t2=11。 | **采纳** ATL/CTL 的 EWMA 形式（独立实现）。**改进**：TRIMP 改为逐个样本积分，因为 e^x 是凸函数，用平均心率会低估间歇训练（`tests/test_load.py::test_integration_beats_avg_hr_for_intervals` 验证）。**不采纳** Banister 表现拟合：没有客观的表现测试数据，拟合 4 个参数会过拟合。 |
| **gireeshkbogu/AnomalyDetect**（Mishra 2020 的代码） | MIT | `scripts/rhrad_online_24hr_alerts_v7.py`、`rhrad_offline.py`、README、`data/`、`results/` | 静息心率定义：之前 12 分钟内步数为 0 时的心率；先做 400 点平滑再降采样到每小时；基线窗口 744 小时（31 天）；**EllipticEnvelope 固定 `contamination=0.1`**，所以按构造就有约 10% 的小时被判异常；`seasonal_decompose(freq=1)` 实际上什么也没做；24 小时内 ≥6 个异常小时判 RED，≥1 个判 YELLOW。 | **采纳**：个人约 1 个月的基线、多天持续才报警、分级报警，以及静息心率的定义（用在真实数据检验里）。**不采纳**固定污染率模型：它公布的结果在 75 天里有 67 天至少有一个异常小时（见 `docs/real_data_check.json`），误报负担不可接受。改用 Page CuSum 加多信号一致（参考 Alavi 2022）。 |
| **ghammad/pyActigraphy** | GPL-3.0 | `pyActigraphy/sleep/scoring/sri.py`、`scoring_base.py`（SRI 文档） | SRI 的实现：把同一时刻、相隔 24 小时的两个点分为一组，取状态相同的概率，再换算成 `200·mean − 100`（Phillips 2017）。 | **采纳**定义（独立重写）。**改进**：未观测到的日子从配对里排除，不当作"清醒"处理，否则漏戴手表会被算成作息不规律（`test_sri_missing_days_excluded_not_counted_awake`）。 |
| **raphaelvallat/yasa** | BSD-3 | `src/yasa/sleepstats.py` | AASM 口径：TIB、SPT、WASO、TST = 各睡眠阶段之和（不含伪迹）、SE = TST/TIB、SME = TST/SPT。 | **采纳**口径：TST = 核心 + 深睡 + REM + 未细分（取并集，不重复计）；手表没有"在床"数据时，效率实际是 SME（TST/SPT），文档注明。 |
| **neuropsychology/NeuroKit** | MIT | `neurokit2/hrv/hrv_time.py` | SDNN = `nanstd(rri, ddof=1)`；RMSSD 的定义；CVNN = SDNN / MeanNN。 | 确认 Apple 给的 HRV 是**约 1 分钟窗口的 SDNN**，和 RMSSD 不是一回事，不能和 WHOOP/Oura 比较。手表不导出 RR 间期，所以不重复计算 HRV 指标，只对 Apple 的 SDNN 取 ln 后做个人化处理。 |
| **simonw/healthkit-to-sqlite** | Apache-2.0 | `healthkit_to_sqlite/utils.py` | 用 `XMLPullParser` 流式解析，每处理一个元素就 `root.clear()`，内存占用固定；`MetadataEntry` 被展开成列；**没有跨来源去重**。 | **采纳**流式解析思路（`iterparse` + clear）。去重自己实现（`ingest/dedup.py`）。 |
| **tdda/applehealthdata** | MIT | `applehealthdata.py` | `ET.parse` 把整个 XML 读进内存，几 GB 的导出文件放不下；同样不去重。 | 只作反面参考。 |
| **GoldenCheetah/sweatpy** | MIT | `sweat/metrics/heartrate.py`、`hrm/heartrate_models.py` | 只有心率–功率模型，没有 TRIMP/PMC 的实现。 | 不适用（Apple Watch 没有功率数据）。 |
| **Aura-healthcare/hrv-analysis**、**PGomes92/pyhrv**、**rhenanbartels/hrv** | GPL-3 / BSD-3 / BSD-3 | 只看了结构 | 都需要 RR 间期序列。 | 不适用：Apple Health 导出里只有心率和 SDNN 样本。 |

## 能否在本环境验证

- GitHub 可以访问，Simula/PMData、Zenodo、PhysioNet 被网络策略拦截（代理返回 403），所以**无法下载大型公开数据集**做外部验证。
- 唯一可用的真实生理数据，是 AnomalyDetect 仓库自带的 2 名受试者、各 75 天的分钟级心率和步数（Fitbit）。它没有症状日期标签，只能用来检验报警负担，不能检验准确率。

## 刻意没有做的事

- 不照搬 WHOOP/Oura/Garmin 的专有评分（Strain 0–21 的内部算法、Body Battery 等）：都没有公开、可验证的公式。保留 0–21 显示，只是为了延续 v0.1 的习惯，并在文档里标明它是单调换算，不是 WHOOP 算法。
- 不对深睡和 REM 打分：消费级手表的睡眠分期准确度有限（Chinoy 2021），只做描述。
- 不把 ACWR 用作受伤风险预测（Impellizzeri 2020；Lolli 2019），只作负荷突增的描述性提示。
- 不用机器学习黑箱：个人数据量小（刚开始积累），而且结果必须可解释、可复现。
