# 阶段二 P3 交接单 v1 · P4 接手执行 T29 和 T30

2026-12-15 · 交出方 P3 · 接收与执行方 P4 · G1 基线 `P1_all@1f93dc3`

**P3 已完成 T26 和 T28 的独立实验。P4 完成自己的 T27、T28 并与 P3 确认 G2A 后，直接在本机代跑下列两步。** 模型留在 P4 本机配对验证，无需传回 P3 再执行。此交接授权 P4 代跑，G2A 和正式实验结果按实际完成情况登记。

| 剩余步骤 | P4 代跑的 P3 工作 | 完成标志 |
|---|---|---|
| [第一步 T29](#第一步-t29) | 四折 PPO、RecurrentPPO 正式重训和无门限验证 | 24 个模型、24 条验证记录与对账结果 |
| [第二步 T30](#第二步-t30) | 复用 P4 正式 SAC/TQC 模型，逐折比较简单门限并登记结论 | 4 份逐折报告及冻结台账，与 P4 的 Critic 台账一并交 P5 |

P4 原有的 SAC/TQC 正式训练与 Critic 门限任务仍按[阶段二执行计划](../阶段二开发、验证与测试执行计划.md)完成。已完成且符合冻结条件的 P4 正式模型直接复用。两步均只使用训练集和验证集。

## 开跑前核对 G2A

### 执行环境

- 在 P4 的阶段二集成分支上使用 `P3_stage2` 的代码和配置，保留 P4 的 T27 改动。若尚未集成，可在已有 P4 工作分支上先 `git fetch origin P3_stage2`，再查看 `git diff --stat 1f93dc3 origin/P3_stage2` 并将该分支集成到自己的开发分支。核对 `src/backtest/runner.py`、`src/train_model/runner.py` 和门限逻辑，保留 G1 环境源码。记录实际执行的提交号，无需改动 `main`。
- 以下 PowerShell 命令均从集成后的仓库根目录运行。激活项目 Python 环境，示例使用 CUDA。P3 开发折使用 RTX 5080 Laptop、PyTorch 2.8.0+cu128、SB3 和 sb3-contrib 2.7.1。记录 P4 实机版本与差异。无需 P3 本地的 `results`、Pilot 压缩包或早期消融分支。
- 按 [G1 §6.1](handoff_stage2_environment_v1.md#61-本地数据准备)重建四折数据，核对文末指纹。若 P4 已生成相同口径的四折等权基线并放在下面的固定目录，直接复用。脚本将复核清单和净值文件。遇到残缺或不一致的目录先排查，不覆盖旧结果。

```powershell
foreach ($fold in 'fold_1','fold_2','fold_3','fold_4') {
    $data = "datasets/sse48_stage2/$fold"
    $base = 'results/p3_stage2/equal_weight'
    if (Test-Path "$base/$fold/run_manifest.json") { continue }
    python scripts/run_equal_weight_baseline.py --split validation --data "$data/val_data.csv" --benchmark "$data/val_index.csv" --train-config config/train_model_stage2_p3_candidate.json --output-root $base --output-name $fold --suspension-policy defer_reserved_cash --unit-mode integer_virtual_units
    if ($LASTEXITCODE -ne 0) { throw "Baseline failed for $fold" }
}
```

### P4 在本机完成开发折配对

P4 按 [G1 §6.3–6.5](handoff_stage2_environment_v1.md#63-工作内容与分工)完成配置、Critic 诊断和消融。比较自动熵与固定 0.005，TQC 的 drop 2、4 分别标定。先比较 λ=0，再核对 τ=0.05、λ=0.0015。PPO 初始化偏置只用于 P3 算法。开发折使用 Fold 1、2，seed 42，`run_type=pilot`，建议请求 20,000 步。

选定同一环境的一组 SAC/TQC Pilot。下面的 `$pilotRoot` 和第二步的 `$mainRoot` 分别改为 P4 相应配置中的 `output.trained_models_dir`。目录结构沿用训练入口的 `<根目录>/<fold>/<算法>/*.zip`。每个根目录只放该组模型，保留 ZIP 内置元数据。若多组实验在同一目录，可将目标 ZIP 原样复制到独立目录，避免误选。回放输出目录必须尚未创建，重跑时换新目录。

```powershell
$pilotRoot = 'trained_models/p4_stage2_pilot'
foreach ($fold in 'fold_1','fold_2') {
    $models = @(foreach ($algo in 'sac','tqc') {
        Get-ChildItem -LiteralPath "$pilotRoot/$fold/$algo" -File -Filter '*.zip' -ErrorAction Stop | Select-Object -ExpandProperty FullName
    })
    if ($models.Count -ne 2) { throw "Expected two pilot ZIPs for $fold" }
    python scripts/p3_stage2_simple.py --pilot --fold $fold --models @models --output "results/p3_pair/pilot/$fold" --device cuda
    if ($LASTEXITCODE -ne 0) { throw "Pilot replay failed for $fold" }
}
```

每折检查 `summary.csv` 的 8 条记录和 `review.json`，结合 P4 的 Critic 首日、轨迹和闭环诊断，按[环境交接单 §6.4](handoff_stage2_environment_v1.md#64-约定执行顺序与-g2-启动门禁)核对以下四项。

1. 日均最大单股权重低于 20%，有效持股数至少 10。
2. 低于 5 元和高于 100 元的股票均能形成 2%–5% 仓位。
3. 可判定种子上至少两个非零门限候选有成交，拒绝率在 5%–85%。结合首笔成交、活跃日、平均仓位和无门限对照排除近似空仓。简单门限拒绝率分母为排除强平后能形成整单位请求的资产日，分子为其中被比例门限拦截的资产日。分母为零记缺失，取整归零与停牌另记。
4. 逐股成交与账户对账通过，RecurrentPPO 跨步状态与回合重置通过。P3 已有证据见下方开发折记录。

将四项结论、证据路径、双方确认日期、代码版本和配置指纹记入冻结记录。P3/P4 共同确定 τ、λ、各算法超参、TQC 截断、门限候选、近似空仓与并列缺失判定、年度重置等权口径。若任一项未过，保留诊断，只做必要的开发折修复对照。**全部通过并登记后，P4 直接执行下列两步。**

## 第一步 T29

P4 负责运行 P3 的正式矩阵。四折 × PPO、RecurrentPPO × 种子 42、2024、2026，每次请求 100,000 步。下面以双方原样采纳 [P3 候选配置](../../config/train_model_stage2_p3_candidate.json) 为例。若有调整，改用复核后冻结的配置路径，输出到新目录。不要用零惩罚对照启动正式训练。

```powershell
$cfg = 'config/train_model_stage2_p3_candidate.json'
$out = 'results/p3_t29'
python scripts/p3_stage2_runs.py --config $cfg --output $out
if ($LASTEXITCODE -ne 0) { throw 'T29 preflight failed' }
$plan = Get-Content -Raw -Encoding utf8 "$out/plan.json" | ConvertFrom-Json
if ($plan.jobs.Count -ne 24) { throw 'Expected 24 P3 jobs' }
python scripts/p3_stage2_runs.py --config $cfg --output $out --execute
if ($LASTEXITCODE -ne 0) { throw 'T29 interrupted. Inspect the training log before resuming.' }
$rows = @(Import-Csv "$out/candidates.csv")
if ($rows.Count -ne 24 -or @($rows | Group-Object fold,algorithm,seed).Count -ne 24) { throw 'Incomplete P3 matrix' }
```

第一条 Python 命令只生成计划，带 `--execute` 的命令才会训练、独立回放和对账。中断后确认旧进程已退出，在同一目录用同一配置重跑本段。程序复核并复用已完成项，未完成的训练会从头另起。保留 `plan.json`、`candidates.csv` 及表内相对路径指向的模型和检查文件，逐项核对实际步数、异常和模型 SHA256。

P4 自己的 24 次 SAC/TQC 训练和无门限验证使用 P4 的正式入口。合计每折应有 12 个无门限候选，四折共 48 个。P3 的训练脚本只负责其中 24 个。

## 第二步 T30

复用 P4 的 24 个正式 ZIP，每折为 SAC、TQC 各 3 个种子，`run_type=main`。用同一个模型跑无门限和 `a_min ∈ {0.05, 0.10, 0.20}`。若 G2A 冻结了其他候选，先同步更新并验证 `scripts/select_p3_simple.py` 的 `STAGE2_CANDIDATES` 及对应数量检查。

```powershell
$mainRoot = 'trained_models/p4_stage2_main'
foreach ($fold in 'fold_1','fold_2','fold_3','fold_4') {
    $models = @(foreach ($algo in 'sac','tqc') {
        Get-ChildItem -LiteralPath "$mainRoot/$fold/$algo" -File -Filter '*.zip' -ErrorAction Stop | Select-Object -ExpandProperty FullName
    })
    if ($models.Count -ne 6) { throw "Expected six main ZIPs for $fold" }
    $out = "results/p3_pair/main/$fold"
    python scripts/p3_stage2_simple.py --fold $fold --models @models --output $out --device cuda
    if ($LASTEXITCODE -ne 0) { throw "T30 replay failed for $fold" }
    if (@(Import-Csv "$out/summary.csv").Count -ne 24) { throw "Incomplete replay for $fold" }
}
```

- **复核报告。** 每折 6 个无门限对照、18 个门限结果，四折共 96 条验证记录。逐折核对 `summary.csv`、`review.json` 中的模型指纹、配对差值、首笔成交、活跃日、拒绝率、仓位与异常。中断时只重跑未完成折，使用新的输出目录。
- **登记结论。** `review.json` 的 `pending_review` 表示仍需人工判定。P4 按 G2A 已登记规则逐折填写简单门限台账，保留原始报告。P3 提议排除失效和近似空仓候选，六个验证 Sharpe 完整有效时按均值选优，距最高均值不超过 1e-9 时取较小门限。缺项或非有限值不参与排名，无可用候选则明确记录失败。以双方冻结版本为准。Critic 门限另按 P4 规则登记，禁止用其他模型、种子或无门限结果补缺。

### 完成后交给 P5

P4 汇总本次代跑产物和自己的结果，与 P3 共同提交 `docs/handoffs/handoff_stage2_training_validation_v1.md`。写明实际执行人、运行提交、配置、各折模型与验证清单、简单和 Critic 门限台账、等权基线、复现入口及未解决异常。台账至少记录折、算法与种子、模型指纹、候选、有效性与原因、最终门限、报告路径和确认日期。

按角色分别归档，`final_deliverables/P3_stage2/` 仅放 `P3_stage2.zip` 和 `README.md`，P4 对应放在 `final_deliverables/P4_stage2/`。ZIP 内保留模型、配置、指标与交接材料。P5 负责逐折选模，全部门限和选模登记后再安排正式测试。

## 附录 · 开发折复现与数据指纹

### P4 已有开发折模型时跳过本节

若尚缺配对模型，在完成 T27 并准备好 `config/train_model_stage2_p4.json` 后，可按下例生成一组 Pilot。每种消融配置请使用独立的模型、日志和结果目录。Fold 1 验证区间为 2022-01-04 至 2022-12-16，Fold 2 为 2023-01-03 至 2023-12-15。

```powershell
foreach ($fold in 'fold_1','fold_2') {
    foreach ($algo in 'sac','tqc') {
        python scripts/train_template.py --config config/train_model_stage2_p4.json --dataset $fold --algorithm $algo --seed 42 --run-type pilot --timesteps 20000 --device cuda
        if ($LASTEXITCODE -ne 0) { throw "Pilot failed for $fold / $algo" }
    }
}
```

保留训练清单、模型 SHA256、实际配置与步数、验证指标和对账结果。P4 同时记录动作分位数、Critic 首日 `day0_delta`、轨迹分位数与失败原因。

### P3 推荐对齐的配置

保留 G1 v2 环境和 τ=0.05，λ=0.0015，随机训练回合 504 日。PPO 和 RecurrentPPO 均使用学习率 0.00005，熵系数 0.01，n_steps=512。新建的 [候选配置](../../config/train_model_stage2_p3_candidate.json) 中，PPO 动作层偏置初值设为 0.10，RecurrentPPO 为 0.12。仅在训练开始时统一初始化，此后偏置随梯度更新。推理、成交顺序、资金约束和环境源码保持原样。原 [零惩罚配置](../../config/train_model_stage2_p3.json) 继续保留。

| 开发折 | 算法 | 日均最大单股权重 | 有效持股数 | 平均股票仓位 | 验证净收益 | 等权净收益 | Sharpe |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | PPO | 17.77% | 16.39 | 99.14% | −3.72% | −5.29% | −0.115 |
| 1 | RecurrentPPO | 15.77% | 21.12 | 99.11% | −3.92% | −5.29% | −0.106 |
| 2 | PPO | 14.24% | 18.37 | 99.02% | +0.10% | +3.01% | 0.078 |
| 2 | RecurrentPPO | 14.73% | 22.62 | 99.12% | +4.04% | +3.01% | 0.360 |

- 四组均达到最大权重低于 20%、有效持股数至少 10。每组低价股和高价股进入 2%–5% 仓位区间的天数均至少 229 天。高价股为 600519.SS。每组该股仅买入成交 3–4 次，区间天数反映了持仓持续时间。组合各有 56–83 个卖出日，平均股票仓位超过 99%。正向初始化可能使策略偏向长期持有。
- 每折验证 232 日，seed 42，请求 20,000 步，实际 20,480。Fold 2 的 PPO 低于等权，Fold 1 两个算法的 Sharpe 均为负。短预算、单种子和两折结果仅支持下一轮候选，无法证明持续超额收益。正式训练后还要检查集中度是否反弹。
- P3 共 2 次短流程和 46 次开发实验。48 次均完成重载与逐股核对，单次 11,088 个成交单元完全相同，账户最大绝对差不超过 5.83 × 10⁻¹⁰ 元。25 次 RecurrentPPO 通过跨步状态和回合重置检查。P3 已复核 G2A 第 ①、②、④ 项在本方的表现。第 ③ 项由 P4 使用真实模型在本机复核。
- PPO 候选运行版本为 ec38784，RecurrentPPO 为 1b599c3。以下路径为 P3 本地留档，未随本分支上传。原始输出依次位于 `results/p3_g2a_fix/init_lr/<fold>/ppo` 与 `results/p3_g2a_fix/init12_lr/<fold>/recurrentppo`。各目录内 m 为模型，r 为训练与验证，check 为独立回放。可选离线交接包按 `pilot/<fold>/<algorithm>` 整理。复现时在[首轮复现命令](../modules/module_stage2_p3_pilot.md#复现入口)中换用候选配置，保留 pilot、seed 42 和 20,000 步参数。

### 修复对照

[首轮记录](../modules/module_stage2_p3_pilot.md)含 28 次消融。下面 18 次沿用 λ=0.0015、熵系数 0.01、seed 42。单独降低学习率、缩小调仓上限、增加训练预算或调整初始化均未使 Fold 1 双算法达标。较低调仓上限配合较低学习率时，Fold 2 的 RecurrentPPO 虽然净收益较高，但有效持股数不足 10 且高价股未进入目标区间。保留 τ=0.05 后，RecurrentPPO 的初值 0.10 在 Fold 1 仍超限，故只对该算法比较 0.12。

表中 RPPO 指 RecurrentPPO。学习率列乘 10⁻⁵，低/高指当日至少一只对应价格组股票进入目标区间的天数，买/卖指组合有实际成交的天数。最后两行请求 30,000 步，其余请求 20,000 步。并发数有差异，耗时仅作运行记录。

| 折 | 算法 | τ | 学习率 | 偏置 | 实际步数 | 最大单股均值 | 有效股数 | 仓位 | 低/高 | 买/卖 | 净收益 | 秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | PPO | 0.02 | 25 | 0.0 | 20480 | 22.59% | 8.89 | 97.43% | 124/13 | 227/226 | -11.08% | 230 |
| 1 | RPPO | 0.02 | 25 | 0.0 | 20480 | 37.50% | 6.86 | 96.31% | 45/25 | 230/228 | -9.38% | 343 |
| 1 | PPO | 0.05 | 25 | 0.1 | 20480 | 21.53% | 10.21 | 99.23% | 82/4 | 193/192 | -9.37% | 253 |
| 1 | RPPO | 0.05 | 25 | 0.1 | 20480 | 36.43% | 7.21 | 99.02% | 15/190 | 165/164 | -10.80% | 369 |
| 1 | PPO | 0.02 | 5 | 0.0 | 20480 | 11.40% | 15.11 | 95.63% | 165/7 | 168/163 | -0.34% | 249 |
| 1 | RPPO | 0.02 | 5 | 0.0 | 20480 | 18.22% | 11.64 | 95.55% | 5/6 | 125/117 | -1.43% | 355 |
| 2 | PPO | 0.02 | 5 | 0.0 | 20480 | 17.45% | 10.01 | 95.13% | 220/8 | 139/134 | -0.79% | 201 |
| 2 | RPPO | 0.02 | 5 | 0.0 | 20480 | 19.13% | 9.28 | 94.49% | 223/0 | 182/180 | +13.34% | 249 |
| 1 | PPO | 0.05 | 5 | 0.0 | 20480 | 22.29% | 9.46 | 98.56% | 38/161 | 134/129 | -7.03% | 227 |
| 1 | RPPO | 0.05 | 5 | 0.0 | 20480 | 28.24% | 7.93 | 98.03% | 228/86 | 136/132 | -11.77% | 340 |
| 1 | PPO | 0.05 | 5 | 0.1 | 20480 | 17.77% | 16.39 | 99.14% | 230/230 | 67/65 | -3.72% | 238 |
| 1 | RPPO | 0.05 | 5 | 0.1 | 20480 | 21.09% | 15.22 | 99.00% | 230/229 | 72/71 | -5.93% | 335 |
| 2 | PPO | 0.05 | 5 | 0.1 | 20480 | 14.24% | 18.37 | 99.02% | 229/230 | 85/83 | +0.10% | 235 |
| 2 | RPPO | 0.05 | 5 | 0.1 | 20480 | 10.31% | 26.14 | 98.92% | 229/166 | 72/71 | +1.87% | 315 |
| 1 | RPPO | 0.05 | 5 | 0.12 | 20480 | 15.77% | 21.12 | 99.11% | 229/229 | 58/56 | -3.92% | 188 |
| 2 | RPPO | 0.05 | 5 | 0.12 | 20480 | 14.73% | 22.62 | 99.12% | 230/229 | 78/75 | +4.04% | 188 |
| 1 | PPO | 0.05 | 25 | 0.0 | 30208 | 28.19% | 6.92 | 99.05% | 68/0 | 191/190 | -7.58% | 355 |
| 1 | RPPO | 0.05 | 25 | 0.0 | 30208 | 31.85% | 5.44 | 98.96% | 67/0 | 196/193 | -3.32% | 514 |

### 数据核对

比对原始清单、折清单及各折六个 CSV 的内容指纹。P3 原始清单 SHA256 为 `802e0f4ba828a61404079c4a629e1523aacd48a004b674fccb775dee2fd61a05`，四折根清单为 `250f73066f7f4bdc3a9317c3967c2603e8f7fec0a672593c1573bb234324eaae`。如根清单跨机不同，逐项排查来源和文件指纹。验证基线每年独立满现 100 万，48 股等预算，双边费率各 0.001，整模拟单位，停牌保留现金，年化 252，无风险利率 0。按[复现入口](../modules/module_stage2_p3_pilot.md#复现入口)运行四折基线。

<details>
<summary>展开查看四折共 24 个 CSV 的 SHA256。测试文件仅列指纹，禁止用于调参和选优。</summary>

| 折 | 文件 | SHA256 |
|---|---|---|
| 1 | `train_data.csv` | `c11e3cca43a20acc391b8ca09a14220c2526553949b9e1341e8c315b03f0c968` |
| 1 | `train_index.csv` | `4901edb5a5082455812cd71586b127a0bb69b44de9673557c60f48183962b841` |
| 1 | `val_data.csv` | `aade70b0f69a00a9c0c8e6558ed8c9b21faa90cb3003220fb0180813b536cddf` |
| 1 | `val_index.csv` | `1cc4ffeb7c0dc9009e54adb39a15fcf38819da3345f0705dd708e361b510ec6a` |
| 1 | `trade_data.csv` | `16d3b53050214e3a08565f3c65b6b930d8c1e85c5fe1d4baa4cc17337a618be4` |
| 1 | `test_index.csv` | `0152d581b1905aa21d1db203bb3a9dec91d8b961d3ff5b50f1d8bfe76902675c` |
| 2 | `train_data.csv` | `159c5de36d663ca4586ba3fd1c9e4a306b2c3683d53945e8d69038ff2b7dffcf` |
| 2 | `train_index.csv` | `12361dfeef8a2adf51eec1e470914e5ef09bf643aad891ba75de5e8709183c27` |
| 2 | `val_data.csv` | `b84958994cf97dd8998bbdc9c43c99a2183725713c75a29f96dea90bd26036c6` |
| 2 | `val_index.csv` | `e607453f3ea29145a2a9f8135bd24e451597f8b7fd639636dd9b3f79f1750bf7` |
| 2 | `trade_data.csv` | `a2b282ee022f5151e9988187aab6011747df6fdd60b4fca1eb6173301ea50560` |
| 2 | `test_index.csv` | `5202656768babcbe4bef0f49ce8055d81d65512b8c3d392a4badfb638d1f718d` |
| 3 | `train_data.csv` | `6ef9d1c0486b0ff1cecb1aadc0baf4eea2a09892ddf1c10f49b0ddcbb34c20c3` |
| 3 | `train_index.csv` | `ab01d895d77d5c81ccaeff00767a89ad9c80dadb453758d2e6a1d4b0e309380b` |
| 3 | `val_data.csv` | `adea16909ae95835eac1898c210765683cfe304b7b413423a7455495846bb624` |
| 3 | `val_index.csv` | `4ba5d8ca89e42d9ab0b718e501b53d5bc92fa83cb309d932034d34c8442952bd` |
| 3 | `trade_data.csv` | `2f96a0811ebbb09e62a2617d079a1dd8dc42177311809ceb9028411b1f942d62` |
| 3 | `test_index.csv` | `baf2dc84eac3bf262217993c30414fa45898ef94ed46b9cfe78d231a471c8f41` |
| 4 | `train_data.csv` | `3edf3b7cac59a5fad617d2ba559c114a79aa2dcb94e2bcfbd6dcefb7bac616c6` |
| 4 | `train_index.csv` | `11b82cf6ba5494d6999dd25278600f15b0f5468c8c03606363cdc2baf1eaad2f` |
| 4 | `val_data.csv` | `c8ccf7652f4a58f8ab8465615fba0ba5880c68a6883c45dffcd9b7cad657c1f4` |
| 4 | `val_index.csv` | `7ed24c89783143c3e6310318982348caba4e1db4b9617578a2f34e9f7c4125e9` |
| 4 | `trade_data.csv` | `c65fdfef96c089aeca0620a2a3c498edcd019d63954968d1e47d5116728cffd8` |
| 4 | `test_index.csv` | `c23c1688e0c57698e57a2fedd6fd6d61a827e363b4821c8adcfadbe88d218eda` |

</details>
