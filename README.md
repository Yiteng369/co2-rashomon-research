# CO₂ Rashomon Set Pilot

这是 CISP-BMEI 会议论文的单站点、可复现实验骨架。它研究一个明确问题：在整体目标值近似相同的稀疏决策树中，哪些大气 CO₂ 测试日期的“次日上升/不升”预测会随模型选择而改变？

当前版本完成了数据准备、时间序列特征、严格的时间顺序划分、仅训练集拟合的二值化、基线分类器、官方 PRAXIS 接口适配、经验功能去重、点级不稳定性和可视化。它不会生成或提交伪造的实验数据与论文结果。

## 研究定义

主任务为下一日 CO₂ 变化方向：

\[
y_t = \mathbb{1}[c_{t+1}-c_t>\tau]
\]

默认 `target.method: zero`，所以 \(\tau=0\)。也可使用 `training_median`，此时阈值只从训练集目标变化拟合。

PRAXIS 的默认参数已经固定为：

- 最大深度 `depth=3`
- 叶节点正则 `lambda_reg=0.01`
- Rashomon 容差 `epsilon=0.03`
- 随机种子 `42`

对测试点 \(i\)，若 Rashomon set 中预测正类的模型比例为 \(p_i\)，点级不稳定性定义为：

\[
U_i=4p_i(1-p_i)
\]

`0` 表示所有模型一致，`1` 表示正负预测各占一半。代码同时报告树结构等权结果和经验预测函数等权结果。

## 项目结构

```text
configs/                 实验配置示例
data/raw/                本地原始数据（Git 忽略）
data/interim/            中间数据（Git 忽略）
data/processed/          处理数据（Git 忽略）
results/                 实验结果（Git 忽略）
src/co2_rashomon/
  data.py                单站点读取、QC、日聚合、因果填补
  features.py            滞后、变化、滚动、斜率、日历与质量特征
  splitting.py           60/20/20 时间划分和 purge gap
  binarization.py        仅训练集拟合的分位数二值化
  baselines.py           Majority、Persistence、Logistic、CART、RF
  praxis_adapter.py      官方 tree-praxis API 的隔离适配层
  instability.py         功能去重和点级不稳定性
  visualization.py       时间轴、分布和驱动因素图
  pipeline.py            单站点端到端流程
tests/                   单元与端到端测试
.github/workflows/       GitHub Actions 测试
```

## 1. 在 VS Code 中安装

建议从项目根目录创建独立环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

在 VS Code 中选择 `.venv` 作为 Python interpreter，然后运行：

```bash
pytest
```

如需完整的 Rashomon set 实验，安装经过当前适配层核验的 PRAXIS 版本：

```bash
python -m pip install -e ".[dev,praxis]"
co2-rashomon inspect-praxis
```

`pyproject.toml` 当前固定 `tree-praxis==0.0.30`。安装名是 `tree-praxis`，Python 导入名是 `praxis`。适配层继续使用既有的 `PRAXIS.fit`、`count_trees_within_mult`、`get_tree_objective` 和 `get_predictions` 调用，并在方法缺失时给出明确错误，而不是猜测 API。

官方来源：

- [PRAXIS GitHub repository](https://github.com/zakk-h/PRAXIS)
- [PRAXIS paper on OpenReview](https://openreview.net/forum?id=sBOOIldhl0)

如果 PyPI wheel 在本机无法安装，可按官方仓库说明使用源码安装；建议将克隆目录放在已被 Git 忽略的 `external/` 中：

```bash
git clone https://github.com/zakk-h/PRAXIS.git external/PRAXIS
python -m pip install -e external/PRAXIS
co2-rashomon inspect-praxis
```

## 2. 准备单站点数据

复制配置并保持真实数据在 `data/raw/`：

```bash
cp configs/pilot.example.yaml configs/pilot.yaml
```

默认配置读取 `data/raw/pilot_station.csv`。日尺度 CSV 的最小字段为：

```text
timestamp,co2
2018-01-01,406.21
2018-01-02,406.48
```

推荐保留完整来源字段：

```text
timestamp,station_id,co2,valid_hours,is_imputed
2018-01-01,PILOT,406.21,24,false
2018-01-02,PILOT,406.48,23,false
```

字段映射全部在 `configs/pilot.yaml` 中修改。如果 CSV 有多个站点，必须设置 `station_column` 和 `station_id`。若未提供 `valid_hours`，日产品的非空日会暂按 24 小时处理，并应在论文数据说明中披露。

对于小时数据，将 `frequency` 改为 `hourly`。流程会先应用可选的原始 QC 筛选，再按 UTC 日均聚合，并计算有效小时数。若设置 `quality_column`，必须同时列出 `accepted_quality_values`。

## 3. 数据泄漏防护

流水线内置以下约束：

1. 所有特征只使用时间 \(t\) 及以前的信息。
2. 缺失处理只支持 `none` 或有最大长度限制的因果前向填充；不提供会使用未来观测的双向线性插值。
3. 先按时间做 60%/20%/20% 划分，并在边界处默认 purge 30 天。
4. 目标阈值只从训练集拟合。
5. 连续特征的二值阈值只从训练集分位数拟合，再原样应用到验证集和测试集。
6. 如果目标日 `is_imputed=true`，该样本会在划分前被排除；输入窗口可以包含插值，但会保留质量特征。
7. 训练、验证、测试从不随机打乱；所有随机模型与树抽样使用固定种子。

## 4. 运行

若先收到多个候选站点，可运行只读筛查；该命令不会聚合、插值、排序或去重原始观测：

```bash
co2-rashomon screen-stations configs/station_screening.yaml
```

如果候选文件不是日尺度数据，筛查会输出 `NOT READY`，而不会擅自调用现有的小时到日聚合路径。

对于已明确授权的 MHD 单高度转换，先运行：

```bash
co2-rashomon prepare-mhd-daily configs/mhd_daily.yaml
```

该命令先独立比较 15 m 与 24 m，再按配置中的有序标准选择一个高度；只保留 `Flag=O`，要求每天至少 18 个有效小时，并按 UTC 日计算算术均值。缺失日不插值，两高度不拼接。

冻结 15 m 结果后，可把 24 m 作为独立的 alternative-series replication 运行：

```bash
co2-rashomon prepare-mhd-alternative-daily configs/mhd_24m_daily.yaml
co2-rashomon run configs/mhd_24m_praxis_epsilon001.yaml --skip-praxis
co2-rashomon run configs/mhd_24m_praxis_epsilon001.yaml
co2-rashomon run configs/mhd_24m_praxis_epsilon003.yaml
co2-rashomon summarize-mhd-24m
```

第二档容差运行会在拟合前逐项锁定第一档的日数据、监督日期、标签、原始特征、二元阈值和矩阵，唯一科学参数差异是 `epsilon`。24 m 与 15 m 不拼接、不校准，也不作逐日期不稳定性比较；正确表述是 “alternative single-height MHD series replication, with height, period, instrumentation, and missingness jointly varying”。

先验证配置：

```bash
co2-rashomon validate-config configs/pilot.yaml
```

在尚未安装 PRAXIS 时，可先完整检查数据、特征和基线：

```bash
co2-rashomon run configs/pilot.yaml --skip-praxis
```

安装 PRAXIS 后运行完整 pilot：

```bash
co2-rashomon run configs/pilot.yaml
```

也可以不用 console command：

```bash
python -m co2_rashomon run configs/pilot.yaml
```

## 5. 输出

默认输出到 `results/pilot/`：

```text
data/
  prepared_daily.csv
  features_train.csv
  features_validation.csv
  features_test.csv
  binary_train.csv
  binary_validation.csv
  binary_test.csv
tables/
  model_performance.csv
  evaluated_trees.csv
  functional_groups.csv
  point_instability_tree_weighted.csv
  point_instability_functional.csv
figures/
  functional_instability_timeline.png
  instability_histogram.png
  instability_drivers.png
metadata/
  resolved_config.yaml
  environment.json
  data_summary.json
  split_summary.json
  binarization_manifest.json
  praxis_summary.json
  run_summary.json
```

`point_instability_functional.csv` 是主分析表。功能等价目前定义为：模型在训练、验证和测试特征上的预测向量完全相同；去重不读取测试标签，因此不会用测试真值选择模型。它仍是有限样本上的经验等价，不代表整个二元特征空间中的数学函数等价。

常规 pilot 若符合容差的树超过提取上限，会使用固定种子的可复现选择。正式 MHD 实验使用确定性的 index-distributed 策略覆盖完整合格索引范围。所有运行都会分别记录 PRAXIS 内部集合、formal eligible set 与实际提取数量，避免把子集误报为完整集合。

## 6. 当前边界与下一轮实验

当前骨架是单站点最小可发表实验，不包括：

- TreeFARMS 小规模精确集合验证；
- 多个 `epsilon` 的批量敏感性矩阵；
- threshold guessing 与固定分位数二值化的对比；
- 多站点层次统计与 block bootstrap；
- PRAXIS 连续回归扩展。

当前本地环境已使用 `tree-praxis==0.0.30` 完成接口验证和真实 MHD 运行。若在另一环境中检测到版本不一致或必要方法缺失，程序会停止并在 `run_summary.json` 中记录原因。

建议完成真实 pilot 后依次检查：

1. 最佳稀疏树是否明显优于 majority/persistence，并接近 Logistic/RF；
2. `epsilon=0.03` 下是否存在足够多的独立预测函数；
3. 高不稳定测试点是否达到可分析数量；
4. 结果是否集中在高波动、趋势反转或低数据质量窗口；
5. 再扩展 `epsilon ∈ {0.01, 0.03, 0.05, 0.10}` 与小规模精确验证。

## 7. 独立第二站资格核验（CRP / MLH）

冻结 MHD 15 m 与 24 m 结果后，项目按独立站预注册流程核验了 CRP 14 m 和 MLH 5 m。精确 ICOS 对象元数据均把 `R`、`U`、`O` 列为 good flags；`U` 的 ATC 含义为“人工质量控制前数据正确”。因此两站均按 `VERIFIED USABLE` 进入筛查，但报告保留了 `U` 尚未经人工 QC 的科学限制。

筛查与基线命令为：

```bash
co2-rashomon screen-second-station configs/second_station_screening.yaml
co2-rashomon run configs/mlh_5m_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-second-station-readiness --output-root outputs/second_station
```

筛查只保留固定高度的非哨兵数值 `U` 观测，要求每天至少 18 个不重复 UTC 小时，保存日均值、中位数、总体标准差、有效小时数和覆盖率；不插值、不拼接高度，缺失日会中断 lag 与 rolling window。MLH 5 m 按数据量、类别可用性、缺口和覆盖率的预注册顺序胜出，选择过程中未读取基线或 PRAXIS 结果。

MLH 基线阶段最终为 `NOT READY`：训练、验证、测试样本分别为 321、77、98，验证和测试分区未达到每个分区至少 100 个样本的既定门槛。因此项目没有运行 ε=0.01 或 ε=0.03 的 PRAXIS，没有生成跨站点 Rashomon 比较，也不能据此声称跨独立站复现。当前证据分类为 `REPLICATED ACROSS TWO MHD SERIES; CROSS-STATION REPLICATION NOT EVALUABLE UNDER THE PREREGISTERED SAMPLE-SIZE CRITERION`。

主要审计文件位于：

```text
outputs/second_station/flag_semantics_report.{md,json}
outputs/second_station/station_screening.{csv,json}
outputs/second_station/selection_preregistration.{md,json}
outputs/second_station/baseline_results.csv
outputs/second_station/baseline_readiness_report.json
outputs/second_station/stopping_decision.json
```

两份 MLH PRAXIS 配置只用于锁定未来方案；在就绪门槛或数据来源未发生经过记录的改变前，不应执行它们。

## 8. 外部独立站候选筛查（CBW / PAL / ZSF）

CRP/MLH 阶段因既定样本量门槛无法开展跨站复现后，项目预注册了三个新的独立站候选：Cabauw 127 m、Pallas 12 m 和 Zugspitze 3 m。筛查使用 ICOS 当前 European ObsPack `2026.2` 对象，逐文件核对 PID、SHA-256、固定高度、产品日期、小时频率、`WMO CO2 X2019` 标度以及 `R/U/O` good flags。

运行命令为：

```bash
co2-rashomon screen-external-stations configs/external_station_screening.yaml
```

该命令要求预注册文件已经存在，并严格执行：固定高度、每天至少 18 个有效 UTC 小时、算术日均值、无插值、缺口不跨越、60/20/20 时间划分、两个 30 日 purge gap、每个分区至少 100 个样本，以及只从训练分区拟合二值阈值。选站在任何基线拟合前完成；基线性能、PRAXIS 集合大小、预测不稳定性和与 MHD 的相似性均不参与排序。命令只生成候选筛查和基线就绪诊断，不调用 PRAXIS。

当前筛查选择 Pallas 12 m，并以 `READY WITH CAUTIONS` 停止在 PRAXIS 之前。主要文件为：

```text
outputs/external_station/candidate_preregistration.md
outputs/external_station/candidate_screening.{csv,json}
outputs/external_station/data_only_selection_lock.json
outputs/external_station/selection_decision.{md,json}
```

原始 ICOS/ObsPack NetCDF 和派生输出默认被 Git 忽略。公开代码时保留配置、代码和测试，不应重新分发受 ICOS fair-use 说明约束的数据文件。

## 9. Pallas 独立站 PRAXIS 复现实验

Pallas 12 m 主实验严格使用 `R/U/O` good flags、每天至少 18 个有效小时、无插值和不跨越日历缺口。`U` 为产品定义的可用值，但代表人工质量控制前已接受的数据；项目在查看 PRAXIS 结果前预注册了仅保留 `R/O` 的严格敏感性分析。该敏感性分析现已完成并冻结，未改写主实验。

复现实验按固定顺序运行：

```bash
co2-rashomon prepare-pallas-daily configs/pallas_daily.yaml
co2-rashomon run configs/pallas_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-pallas-preflight \
  --output-root outputs/pallas \
  --run-root outputs/pallas/praxis_epsilon001
co2-rashomon run configs/pallas_praxis_epsilon001.yaml
co2-rashomon run configs/pallas_praxis_epsilon003.yaml
co2-rashomon summarize-pallas \
  --output-root outputs/pallas \
  --frozen-before-manifest /tmp/pallas_replication_frozen_before.sha256
```

最后一步完成逐日 U-flag 上下文、epsilon 敏感性、确定性分布索引收敛、与冻结 MHD 15 m/24 m 结果的比例比较、每个测试序列 2,000 次的 30 日移动区块 bootstrap，以及冻结结果校验。`--frozen-before-manifest` 必须是本轮工作开始前生成的受保护 MHD、CRP/MLH 和外部选站文件 SHA-256 清单；任何受保护文件变化都会使总结命令停止。

当前冻结结论为 `SUBSTANTIAL CROSS-STATION REPLICATION`。epsilon=0.01 完整提取 64 棵合格树并得到 27 个经验函数；epsilon=0.03 的正式合格数为 13,839，按预注册规则提取 10,000 个确定性分布索引并得到 2,171 个经验函数。后者是子集结果，不能解释成完整合格集合上的均匀模型分布。

严格 QC 敏感性分析按以下顺序运行：

```bash
co2-rashomon audit-pallas-primary-freeze
co2-rashomon prepare-pallas-strict-qc-daily configs/pallas_strict_qc_daily.yaml
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-pallas-strict-qc-preflight
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon001.yaml
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon003.yaml
co2-rashomon summarize-pallas-strict-qc
```

严格日数据排除了全部 1,847 条 `U` 小时观测，较主分析减少 78 个保留日；训练、验证、测试仍分别有 3,091、1,000 和 1,001 个样本。epsilon=0.01 完整提取 70 棵合格树并得到 32 个经验函数；epsilon=0.03 的正式合格数为 10,081，按同一确定性分布索引规则提取 10,000 棵并得到 2,017 个经验函数。在 938 个共同测试日上，主分析与严格分析的 U Spearman 相关为 0.9816，多数预测一致率为 97.01%，U>0.50 日期的 Jaccard 为 0.8886。预注册多指标判据的冻结分类为 `ROBUST TO STRICT QC`。epsilon=0.03 仍是缺少 81 棵合格树的确定性子集，不能描述为完整合格集合。

主要结果位于：

```text
outputs/pallas/final_report.md
outputs/pallas/replication_summary.json
outputs/pallas/epsilon_comparison.{csv,json}
outputs/pallas/extraction_convergence.csv
outputs/pallas/extraction_convergence_summary.json
outputs/pallas/cross_station_comparison.{csv,json}
outputs/pallas/cross_station_interpretation.md
outputs/pallas/block_bootstrap_summary.csv
outputs/pallas/block_bootstrap_details.json
outputs/pallas/primary_result_freeze.json
outputs/pallas_strict_qc/primary_vs_strict_comparison.{csv,json}
outputs/pallas_strict_qc/block_bootstrap_summary.csv
outputs/pallas_strict_qc/scientific_interpretation.md
outputs/pallas_strict_qc/sensitivity_summary.json
outputs/pallas_strict_qc/strict_qc_result_freeze.json
```

## 10. GitHub 初始化

本目录创建时不是 Git 仓库。确认数据没有被追踪后，可在 VS Code terminal 中执行：

```bash
git init
git add .
git status
git commit -m "Build reproducible CO2 Rashomon pilot"
```

`data/`、`results/`、`outputs/`、`work/` 和本地环境均已默认忽略，仅保留目录占位文件。公开仓库前请自行选择并添加合适的软件许可证。
