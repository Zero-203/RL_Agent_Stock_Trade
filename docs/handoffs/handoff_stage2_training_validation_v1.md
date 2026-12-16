# 阶段二 G2 训练验证、分折门限冻结与等权基线联合交接说明 v1（P3 + P4 → P5 / P6）

**联合交接方**：
- **P3**（常规组：`PPO`、`RecurrentPPO` 阶段二适配与开发折消融、比例简单门限 `notional_ratio_v1` 实现与选优脚本；前期交接见 [handoff_stage2_p3_pilot_v1.md](handoff_stage2_p3_pilot_v1.md)，基线提交 `0c9622a`）
- **P4**（门限组与联合代跑执行人：`SAC`、`TQC` 正式重训、闭环 `Critic` 门限 `p4_val_closed_loop_v2` 实现与分折冻结、四折年度重置等权基线，并按 P3 授权在本机统一完成联合 `G2A` 确认及 P3 的 `T29`、`T30` 正式矩阵）

**接收方**：P5（`T31` 逐折 12 模型无门限选优、`G3` 四折双冻结、`T32` 正式样本外测试与 `T33` 来源核对）、P6（`T34` 统一报告与图表汇总）<br>
**开发基线与集成分支**：G1 环境基线 `P1_all@1f93dc3` + `P3_stage2@0c9622a` → 联合交付分支 `P4_stage2`（正式矩阵运行提交：`ff55613`）<br>
**双角色受控归档包**：[final_deliverables/P3_stage2/](../../final_deliverables/P3_stage2/)（`P3_stage2.zip` + `README.md`）与 [final_deliverables/P4_stage2/](../../final_deliverables/P4_stage2/)（`P4_stage2.zip` + `README.md`）<br>
**测试隔离状态**：`T26–T30` 及 `G2A / G2B` 已全部完成并通过 92 项离线单元测试；**全程严格零触碰四折 `trade_data.csv`（`split="test"`）**。

---

## 1. 联合执行环境、硬件版本记录与核心交付指纹

### 1.1 实机运行环境与跨机核对记录

| 项目 | P3 开发折机器（`T26 / T28`） | P4 联合正式执行机器（`G2A / T29 / T30 / G2B`） | 对账核验结论 |
| --- | --- | --- | --- |
| GPU / OS | `RTX 5080 Laptop GPU` / Windows | `NVIDIA GeForce RTX 3060 Laptop GPU` / `Windows-10-10.0.22631-SP0` | CUDA 确定性推理与对账 `max_account_difference <= 5.83e-10` |
| Python / PyTorch | Python 3.9+ / `2.8.0+cu128` | Python `3.9.13` / `torch 2.8.0+cu126` | 浮点与算子行为一致 |
| SB3 / sb3-contrib | `2.7.1` / `2.7.1` | `stable-baselines3 2.7.1` / `sb3-contrib 2.7.1` | 版本 **100% 一致** |
| 四折 24 个 CSV 内容指纹 | 见 `handoff_stage2_p3_pilot_v1.md` 附录 | 本机重建 `datasets/sse48_stage2/fold_1..4` | **24/24 个 CSV SHA256 逐字节 100% 一致** |
| G1 共享环境源码 | `src/trading_environment*.py` | `git diff 1f93dc3 -- src/trading_environment*.py` 为空 | **零改动**（`shared=2f7e9d1b2383c93d...`, `stage2=69a668f856c2912e...`） |

### 1.2 冻结配置文件与全局一致性哈希总表

| 交付类别 | 仓库路径 | SHA256 指纹 | 用途与说明 |
| --- | --- | --- | --- |
| 联合 G2A 冻结台账 | [config/stage2_g2a_joint_freeze.json](../../config/stage2_g2a_joint_freeze.json) | `570cf10a79b725dcc0eec636240c7d4d009153142f382a2be16cd902e9e996a6` | 登记四项 G2A 门禁证据、统一环境 `τ=0.05, λ=0.002` 与门限选优规则 |
| P3 正式冻结训练配置 | [config/train_model_stage2_p3_frozen.json](../../config/train_model_stage2_p3_frozen.json) | `feb0b1208598029cb2d13828232cfb7fd2f6248938380e8405d96ec02e35febe` | `PPO (bias=0.10)` / `RecurrentPPO (bias=0.12)`, `lr=5e-5, ent=0.01, n_steps=512, λ=0.002` |
| P4 正式冻结训练配置 | [config/train_model_stage2_p4.json](../../config/train_model_stage2_p4.json) | `1d4199192dd78c0999d7757db0b00eca309b319bd8b7d43747a8752542feae2d` | `SAC` / `TQC (drop=4)`, `lr=3e-4, ent="auto_0.1", λ=0.002`（与 P3 共享完全相同的 `environment` 字典） |
| 简单门限分折冻结台账 | [config/simple_threshold_frozen_stage2.json](../../config/simple_threshold_frozen_stage2.json) | `033a7a1776eba8ce2620cb65e61c1049757e25cac79aaeafa524380a8cfa37c3` | 四折 `notional_ratio_v1`（`a_min ∈ {0.05, 0.10, 0.20}`）6 模型配对选优结果 |
| Critic 门限分折冻结台账 | [config/critic_threshold_frozen_stage2.json](../../config/critic_threshold_frozen_stage2.json) | `a55c6065197546ddc5762bf06408e4cc471afeca47b6eb3fcad9a8f13b2964cb` | 四折 × `{SAC, TQC}` 八组 `p4_val_closed_loop_v2` 闭环选优结果 |
| 年度重置等权基线配置 | [config/equal_weight_stage2.json](../../config/equal_weight_stage2.json) | `034a3780d17a37e08c34a768349546930a9497d1a2de396d0c2f7e7cd7cd74e3` | 每折独立 `¥1,000,000` 满现起步、`1/48` 整模拟单位、停牌保留现金 |
| 统一门限实现哈希 | `threshold_implementation_sha256` | `da4567ede6519ff7dd232ddcbe4b0003f0fc334b84b595238435ddc05bcbca14` | P3 与 P4 全部验证回测（`none` / `simple` / `critic`）统一代码哈希 |
| 四折数据根清单 | `datasets/sse48_stage2/folds_manifest.json` | `55bb48cf14bce687aa7d44ac00a7bd4d6ea63d6fc44aa88984d8ac55030ec098` | 训练/验证/测试日数：`1198/232/242`、`1205/232/242`、`1204/232/243`、`1202/233/200` |

---

## 2. 联合 G2A 准入门禁核查结论（确认日期：`2026-12-16`）

由于 [src/backtest/runner.py](../../src/backtest/runner.py) 的 `summarize_runs` 在跨模型汇总时强制校验所有模型的 `environment` JSON 字符串与 `reference_sha256` 完全一致，P4 在集成 `P3_stage2` 后补做了联合对齐核查（完整记录见 [config/stage2_g2a_joint_freeze.json](../../config/stage2_g2a_joint_freeze.json)）：

1. **门禁 ①（组合分散度）**：
   - P3 的 `PPO (bias=0.10)` 与 `RecurrentPPO (bias=0.12)` 在统一冻结 `λ_conc = 0.002, τ = 0.05` 下，Fold 1 与 Fold 2 四组 Pilot **100% 达标**（`Top1 = 7.78%–19.57% < 20%`，`Effective N = 14.89–29.05 >= 10`，且 Fold 2 PPO 净收益由 `+0.10%` 提升至 `+3.78%` 超越等权基线；证据：`results/stage2_pilot/p3_lam0002_checks/pilot_diagnostics.csv`）；
   - P4 的 `SAC / TQC` 在 `v2` 下将 `Top1` 从阶段一 `80.36%` 压降至 `23.6%–27.6%`、`Effective N` 从 `1.51` 提升至 `6.05–8.07`（叠加 Critic 门限后达 `9.2–10.2`）。额外补充低学习率与高目标熵探针（`R01–R03`: `lr=5e-5/3e-5, target_entropy=18.0`）证实无单股权重上限时贪心买单排序使 off-policy 确定性策略稳态收敛于 `EffN ≈ 6–8`，强行降学习率反而损害收益。双方确认统一采用 **`τ = 0.05, λ_conc = 0.002`**。
2. **门禁 ②（高低价股建仓对称性）**：**通过**。`<¥5` 低价股与 `>¥100` 高价股 `600519.SS` 在 P3 四组 Pilot 中进入 `2%–5%` 权重区间的天数均达 **`203–230` 天**（共 232 日），在 P4 Fold 1/2 TQC Pilot 中茅台均仓分别为 **`3.57%` / `2.21%`**、低价股组为 `18.29%` / `33.85%`。
3. **门禁 ③（双门限拒绝率有效区间 `[5%, 85%]`）**：**通过**。官方配对脚本 `scripts/p3_stage2_simple.py --pilot` 在 `λ = 0.0015`（`results/p3_pair/pilot_lam0015/`）与冻结 `λ = 0.002`（`results/p3_pair/pilot/`）下均确认：两折每个种子的 `a_min ∈ {0.10, 0.20}` **两个非零候选**均非空且拒绝率落在 `6.34%–17.32%`（平均仓位 `99.27%–99.47%`）；P4 闭环 Critic 探针在全部 `v2` 模型上均生成 4 个 `[5%, 85%]` 非空候选。
4. **门禁 ④（逐股成交对账与 RecurrentPPO 状态重置）**：**通过**。全部独立回放 `11,088` 行逐股成交完全一致、账户净值最大差 `0.0` 元（`< 1e-6`），`RecurrentPPO` 的 `lstm_calls_verified` 跨步与回合重置校验 100% 通过。

---

## 3. 四折 48 个正式无门限模型清单与验证集表现（`T29` → P5 `T31` 选模输入）

### 3.1 P5 `T31` 四折 12 模型跨算法可比性验证与验证期 Top-3 预览

P4 已对每折全部 **12 个无门限正式模型**（`3 PPO + 3 RecurrentPPO + 3 SAC + 3 TQC`）调用 `backtest.runner.summarize_runs` 生成跨角色合并验证汇总表 `results/stage2_joint_validation/joint_12models_fold_1..4_unthresholded.csv`，**四折全部通过一致性硬校验（无任何 `Incomparable runs` 异常）**：

| 折次 | 验证区间 | 验证 Sharpe 第一名（`T31` 预期获选预览） | 第一名验证 Sharpe（净收益） | 第二、三名预览 | 同折 48 股年度等权 Sharpe（净收益） | 统一等权基准 `account_value.csv` SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| `fold_1` | `2022-01-04 ~ 2022-12-16 (232日)` | **`recurrentppo` (`s42`)** | **`+0.2004`** (`+0.91%`) | `tqc:s2024` (`+0.1963`), `tqc:s2026` (`-0.0151`) | `-0.2319` (`-5.29%`) | `0c5e10b56403bc85...` |
| `fold_2` | `2023-01-03 ~ 2023-12-15 (232日)` | **`sac` (`s2026`)** | **`+0.8081`** (`+12.48%`) | `ppo:s42` (`+0.6483`), `recurrentppo:s42` (`+0.5145`) | `+0.2912` (`+3.01%`) | `82bfae14cc890a61...` |
| `fold_3` | `2024-01-02 ~ 2024-12-17 (232日)` | **`sac` (`s2024`)** | **`+1.9739`** (`+48.10%`) | `recurrentppo:s42` (`+1.8782`), `tqc:s42` (`+1.7285`) | `+1.5666` (`+30.04%`) | `86a3d1f08ab851ce...` |
| `fold_4` | `2025-01-02 ~ 2025-12-17 (233日)` | **`ppo` (`s2024`)** | **`+1.4682`** (`+19.63%`) | `recurrentppo:s2024` (`+1.3971`), `sac:s2024` (`+1.2514`) | `+0.7815` (`+9.17%`) | `eebff28a44f83613...` |

> 注：最终 `T31` 逐折获选模型由 P5 按预登记选模规则独立复核并写入 `G3` 双冻结清单；上表仅作为 `G2B` 可比性与完整性自检证据。

### 3.2 P3 二十四个正式无门限模型清单（`PPO` / `RecurrentPPO`，`results/p3_t29/candidates.csv`）

所有 24 个模型均请求 `100,000` 步（`n_steps=512` 整倍数实际完成 `100,352` 步），全部通过 `scripts/validate_p3_replay.py` 独立重载逐股对账与 `lstm_calls_verified` 检查：

| 折次 | 算法 | 种子 | 模型相对路径 | 模型 `.zip` SHA256 | 实际步数 | 验证净收益 | 验证 Sharpe | 最大回撤 | `effective_n` | `top1_weight` | `mean_exposure` |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fold_1` | `ppo` | `42` | `results/p3_t29/fold_1/ppo_42/14777d/m/fold_1/ppo/ppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `c720738079b817b2f2c340af082f028f8e022a66982f811d0c5f5a4949e5afd0` | `100,352` | `-4.46%` | `-0.0393` | `-23.76%` | `5.50` | `34.24%` | `99.15%` |
| `fold_1` | `ppo` | `2024` | `results/p3_t29/fold_1/ppo_2024/7e4cdd/m/fold_1/ppo/ppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `0ec55d17d52689d3ec021c4139efaabf9a2ffc52bf293528c017dad36aa3d998` | `100,352` | `-6.05%` | `-0.1825` | `-22.91%` | `8.15` | `25.70%` | `99.31%` |
| `fold_1` | `ppo` | `2026` | `results/p3_t29/fold_1/ppo_2026/0607ce/m/fold_1/ppo/ppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `b8998223b7a38e2374650a6961ca4107441e843baaad5e8e42de491c4fde9907` | `100,352` | `-5.98%` | `-0.1935` | `-18.31%` | `8.10` | `26.86%` | `99.25%` |
| `fold_1` | `recurrentppo` | `42` | `results/p3_t29/fold_1/recurrentppo_42/0ae3b1/m/fold_1/recurrentppo/recurrentppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `561157db09d024a27ac16af9ad9596619adc4bd053ac66219929ab47271b9941` | `100,352` | `+0.91%` | `+0.2004` | `-23.37%` | `4.97` | `58.47%` | `99.32%` |
| `fold_1` | `recurrentppo` | `2024` | `results/p3_t29/fold_1/recurrentppo_2024/04f18c/m/fold_1/recurrentppo/recurrentppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `160d6231418bd5939951c7a7a162ad914a0808250169371370fef3e064ddbcdb` | `100,352` | `-13.27%` | `-0.5012` | `-27.18%` | `11.18` | `25.17%` | `99.35%` |
| `fold_1` | `recurrentppo` | `2026` | `results/p3_t29/fold_1/recurrentppo_2026/5f3e10/m/fold_1/recurrentppo/recurrentppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `ade95f45dc131800a610935c20ef7c18549f1f4200dfb641738d1590ea38ebf4` | `100,352` | `-6.62%` | `-0.2770` | `-19.81%` | `10.51` | `25.35%` | `99.36%` |
| `fold_2` | `ppo` | `42` | `results/p3_t29/fold_2/ppo_42/aa2554/m/fold_2/ppo/ppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `8b9f7a1d5210fadcbf0decc9f315457edc1b961a60637533dc7b7de40a1619de` | `100,352` | `+9.01%` | `+0.6483` | `-13.79%` | `7.83` | `28.07%` | `99.25%` |
| `fold_2` | `ppo` | `2024` | `results/p3_t29/fold_2/ppo_2024/be9324/m/fold_2/ppo/ppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `88abe23424a82a92f3c6074b5465f4a16dcb7217d31fd0b8e28bf2c33eca69ba` | `100,352` | `-2.94%` | `-0.0804` | `-19.76%` | `5.46` | `42.39%` | `99.16%` |
| `fold_2` | `ppo` | `2026` | `results/p3_t29/fold_2/ppo_2026/4782ad/m/fold_2/ppo/ppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `bd834a22d6fb3547502a35af65ea606630a9d6a97af3250af31b1fd572498992` | `100,352` | `-9.08%` | `-0.6470` | `-16.03%` | `9.24` | `28.89%` | `99.30%` |
| `fold_2` | `recurrentppo` | `42` | `results/p3_t29/fold_2/recurrentppo_42/9b9d3e/m/fold_2/recurrentppo/recurrentppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `ac03b62877b33127bcdea4afe1d62bd54ab3e3ced7f549024efc3b889096ef3c` | `100,352` | `+6.66%` | `+0.5145` | `-14.43%` | `12.94` | `23.55%` | `99.11%` |
| `fold_2` | `recurrentppo` | `2024` | `results/p3_t29/fold_2/recurrentppo_2024/c139bd/m/fold_2/recurrentppo/recurrentppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `3499ea25c0ac8fe2496f882e6905c64eba8bc8025a25c613bb3b65c4d2bc9d07` | `100,352` | `+3.77%` | `+0.3780` | `-9.88%` | `12.89` | `18.46%` | `99.17%` |
| `fold_2` | `recurrentppo` | `2026` | `results/p3_t29/fold_2/recurrentppo_2026/08fcb0/m/fold_2/recurrentppo/recurrentppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `a247bcf2ffc59a038677fb99deb92b7a8f4d4b48ed7aa2fec92d239c5b76f4a5` | `100,352` | `-1.91%` | `-0.0783` | `-13.67%` | `10.05` | `25.26%` | `99.20%` |
| `fold_3` | `ppo` | `42` | `results/p3_t29/fold_3/ppo_42/f1577d/m/fold_3/ppo/ppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `ba5121511dece19ad2e9c0d5c352d43bbb589eed1ceb50d2c7c50f4173eff549` | `100,352` | `+25.15%` | `+1.3100` | `-12.11%` | `11.13` | `17.75%` | `99.20%` |
| `fold_3` | `ppo` | `2024` | `results/p3_t29/fold_3/ppo_2024/f59587/m/fold_3/ppo/ppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `9d4d7061e1ca6eed2b1cd73779de869b18c6937d9881b84da32882b1b3aecefa` | `100,352` | `+18.70%` | `+0.9616` | `-17.02%` | `7.10` | `28.67%` | `99.16%` |
| `fold_3` | `ppo` | `2026` | `results/p3_t29/fold_3/ppo_2026/6798df/m/fold_3/ppo/ppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `fa919f1c538389388d82a9a696a796099a6210ba711d9a39b6f9ba4f04d629f9` | `100,352` | `+23.04%` | `+1.1471` | `-12.16%` | `14.53` | `14.69%` | `99.32%` |
| `fold_3` | `recurrentppo` | `42` | `results/p3_t29/fold_3/recurrentppo_42/994cda/m/fold_3/recurrentppo/recurrentppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `21c5c32b8e8c5a8c32230fa543b64695435a43d44e9dc6e8679c1e42d3a232ab` | `100,352` | `+40.39%` | `+1.8782` | `-9.59%` | `18.82` | `13.90%` | `99.30%` |
| `fold_3` | `recurrentppo` | `2024` | `results/p3_t29/fold_3/recurrentppo_2024/3cf3a5/m/fold_3/recurrentppo/recurrentppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `4b88ab475593b22260cc450f138ac48bfb2ce9bfc5e500a5b9a503ce82c12563` | `100,352` | `+22.25%` | `+1.1123` | `-13.64%` | `9.17` | `28.26%` | `99.17%` |
| `fold_3` | `recurrentppo` | `2026` | `results/p3_t29/fold_3/recurrentppo_2026/a20408/m/fold_3/recurrentppo/recurrentppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `f1ac69eebe21f85798c046e2266d59e1ef86e435a0af95610c7d2debeaeaefdf` | `100,352` | `+43.09%` | `+1.6792` | `-14.07%` | `5.30` | `44.23%` | `99.19%` |
| `fold_4` | `ppo` | `42` | `results/p3_t29/fold_4/ppo_42/48a95e/m/fold_4/ppo/ppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `17926f3c969751f63dda166bfe3212f75230db5c93aa7149f047782700f84eb8` | `100,352` | `+14.69%` | `+1.0867` | `-8.76%` | `7.59` | `31.99%` | `99.32%` |
| `fold_4` | `ppo` | `2024` | `results/p3_t29/fold_4/ppo_2024/f95757/m/fold_4/ppo/ppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `f4c9878b86bb48b0dba7b47fe0f6850372b0c7d64c6301a097815a08736fa7dd` | `100,352` | `+19.63%` | `+1.4682` | `-7.76%` | `11.56` | `19.31%` | `99.35%` |
| `fold_4` | `ppo` | `2026` | `results/p3_t29/fold_4/ppo_2026/24c2f6/m/fold_4/ppo/ppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p1.zip` | `dae9d2454cfa0fecfc6fc2fd8a201284f46e9194c1128e8f9df5fbe38ec50ba7` | `100,352` | `+4.95%` | `+0.4617` | `-8.23%` | `11.00` | `22.23%` | `99.39%` |
| `fold_4` | `recurrentppo` | `42` | `results/p3_t29/fold_4/recurrentppo_42/b8b3bd/m/fold_4/recurrentppo/recurrentppo_s42_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `d85ec9f68bc9f7e04fc8a000fec744223328eaffa03c567f61640044851fbfd8` | `100,352` | `+3.77%` | `+0.3567` | `-9.89%` | `12.16` | `19.21%` | `99.26%` |
| `fold_4` | `recurrentppo` | `2024` | `results/p3_t29/fold_4/recurrentppo_2024/f8ed48/m/fold_4/recurrentppo/recurrentppo_s2024_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `935e7e406b4a57636101949f0403a8cbb133236a3414ca888aea727d2d222e6b` | `100,352` | `+16.38%` | `+1.3971` | `-6.90%` | `10.20` | `23.01%` | `99.35%` |
| `fold_4` | `recurrentppo` | `2026` | `results/p3_t29/fold_4/recurrentppo_2026/b8d887/m/fold_4/recurrentppo/recurrentppo_s2026_t100k_lr5em05_n512_b64_ent0p01_init0p12.zip` | `97db27191dce266ca9bf981498136a3eac1e24af60750723e85aa96e3b9a363f` | `100,352` | `+8.23%` | `+0.7373` | `-7.66%` | `12.34` | `18.90%` | `99.38%` |

- **100k 正式训练后集中度复核**：100k 长预算训练后有 17 个模型出现一定程度集中度回升：`fold_1 ppo s42` (`Top1=34.24%, EffN=5.50`), `fold_1 ppo s2024` (`Top1=25.70%, EffN=8.15`), `fold_1 ppo s2026` (`Top1=26.86%, EffN=8.10`), `fold_1 recurrentppo s42` (`Top1=58.47%, EffN=4.97`), `fold_1 recurrentppo s2024` (`Top1=25.17%, EffN=11.18`), `fold_1 recurrentppo s2026` (`Top1=25.35%, EffN=10.51`), `fold_2 ppo s42` (`Top1=28.07%, EffN=7.83`), `fold_2 ppo s2024` (`Top1=42.39%, EffN=5.46`), `fold_2 ppo s2026` (`Top1=28.89%, EffN=9.24`), `fold_2 recurrentppo s42` (`Top1=23.55%, EffN=12.94`), `fold_2 recurrentppo s2026` (`Top1=25.26%, EffN=10.05`), `fold_3 ppo s2024` (`Top1=28.67%, EffN=7.10`), `fold_3 recurrentppo s2024` (`Top1=28.26%, EffN=9.17`), `fold_3 recurrentppo s2026` (`Top1=44.23%, EffN=5.30`), `fold_4 ppo s42` (`Top1=31.99%, EffN=7.59`), `fold_4 ppo s2026` (`Top1=22.23%, EffN=11.00`), `fold_4 recurrentppo s2024` (`Top1=23.01%, EffN=10.20`)（已原样保留供 P5 按预登记规则审查，不做训练后事后剔除）。

### 3.3 P4 二十四个正式无门限模型清单（`SAC` / `TQC`，`trained_models/stage2/`）

所有 24 个模型均训练满 `100,000` 步（为满足 GitHub 非 LFS `< 100 MB` 归档上限，ZIP 内仅清空训练态 Adam 动量张量并保留 `param_groups` 结构，经全量 24 模型逐一校验动作输出与 Critic $\Delta(s,a)$ 浮点误差严格为 `0.0`）：

| 折次 | 算法 | 种子 | 模型相对路径 | 模型 `.zip` SHA256 | 实际步数 | 验证净收益 | 验证 Sharpe | 最大回撤 | `effective_n` | `top1_weight` | `mean_exposure` |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fold_1` | `sac` | `42` | `trained_models/stage2/fold_1/sac/sac_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `cba2f406f2e3754ee8de8f420339d922e6c508f904cefcfa5677da1c8db39f24` | `100,000` | `-9.24%` | `-0.4075` | `-23.96%` | `5.99` | `30.05%` | `99.37%` |
| `fold_1` | `sac` | `2024` | `trained_models/stage2/fold_1/sac/sac_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `806fc7ace97e885ddd7b3809154c4d918493952a79e9fa4318e78d3abf59df7c` | `100,000` | `-5.47%` | `-0.1819` | `-21.31%` | `5.96` | `30.11%` | `99.43%` |
| `fold_1` | `sac` | `2026` | `trained_models/stage2/fold_1/sac/sac_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `12daffd810cbdfb1f4cebb7f98a04fd2da5527106d900d000fa0a1de19116e76` | `100,000` | `-6.14%` | `-0.2363` | `-18.23%` | `6.15` | `29.19%` | `99.41%` |
| `fold_1` | `tqc` | `42` | `trained_models/stage2/fold_1/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `eba1e770af150ea73b1cb34ae0482e30343892e4a7df831a787f58c9aa897cfc` | `100,000` | `-4.98%` | `-0.0697` | `-31.90%` | `4.20` | `50.79%` | `99.57%` |
| `fold_1` | `tqc` | `2024` | `trained_models/stage2/fold_1/tqc/tqc_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `16192605255c6e1fa4b881efcfe6d59d2846fabcef42f5742257666e198aefe6` | `100,000` | `+1.78%` | `+0.1963` | `-14.38%` | `6.16` | `28.56%` | `99.39%` |
| `fold_1` | `tqc` | `2026` | `trained_models/stage2/fold_1/tqc/tqc_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `d621ec50ab80368e674da0caac3403b8f1abc66d950ab4385e75f2692e85de16` | `100,000` | `-1.92%` | `-0.0151` | `-16.00%` | `6.41` | `29.98%` | `99.41%` |
| `fold_2` | `sac` | `42` | `trained_models/stage2/fold_2/sac/sac_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `d57c601cdc00cfecfc36925908dc0f8ad042e269d6adeb3648a5ef00c0aae3c9` | `100,000` | `+6.77%` | `+0.5024` | `-13.39%` | `5.51` | `33.45%` | `99.36%` |
| `fold_2` | `sac` | `2024` | `trained_models/stage2/fold_2/sac/sac_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `0314e0736ecaa9a9b7c991794d28c101f5ca07796abf5cf7e3630b38b5a1a77b` | `100,000` | `-11.01%` | `-0.7217` | `-19.82%` | `4.13` | `42.17%` | `99.33%` |
| `fold_2` | `sac` | `2026` | `trained_models/stage2/fold_2/sac/sac_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `6864476f1864bbbec239ad1cab9b93fd690b71c1ca4128b9182ae60fd1345708` | `100,000` | `+12.48%` | `+0.8081` | `-10.19%` | `5.86` | `33.09%` | `99.42%` |
| `fold_2` | `tqc` | `42` | `trained_models/stage2/fold_2/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `e134747cda0413b994db6c19eaa7696668f6d4b2bb79aa6e4d8c0a2271ce2b36` | `100,000` | `-6.27%` | `-0.4358` | `-18.03%` | `6.23` | `29.58%` | `99.39%` |
| `fold_2` | `tqc` | `2024` | `trained_models/stage2/fold_2/tqc/tqc_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `7a21cbab670f316239cc6cb3bfcaf6a88898908f30f40076ac590bc149f6b6ef` | `100,000` | `-1.66%` | `-0.0090` | `-21.25%` | `5.63` | `30.67%` | `99.44%` |
| `fold_2` | `tqc` | `2026` | `trained_models/stage2/fold_2/tqc/tqc_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `2e3a4c334f862f8f8eb166a1034d926117ea75960ddcbfd7b31e5ffe428d068a` | `100,000` | `+2.20%` | `+0.2271` | `-12.82%` | `6.33` | `29.54%` | `99.48%` |
| `fold_3` | `sac` | `42` | `trained_models/stage2/fold_3/sac/sac_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `6f8806afebe2cfc3099832c0c7eea5efc2fc589bcaa280c7245e8f81e5bf5024` | `100,000` | `+37.19%` | `+1.6216` | `-10.69%` | `5.76` | `31.00%` | `99.34%` |
| `fold_3` | `sac` | `2024` | `trained_models/stage2/fold_3/sac/sac_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `a608d6e4a8aa83cb9b5709b8bc05ec18432d2c5abaf3ac876101158782c6751f` | `100,000` | `+48.10%` | `+1.9739` | `-11.79%` | `5.88` | `33.04%` | `99.50%` |
| `fold_3` | `sac` | `2026` | `trained_models/stage2/fold_3/sac/sac_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `50f4a679aa97619450b5590284335a6cd5d095e3843eca1da916b6715e43f688` | `100,000` | `+22.58%` | `+1.2022` | `-12.25%` | `5.65` | `32.03%` | `99.35%` |
| `fold_3` | `tqc` | `42` | `trained_models/stage2/fold_3/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `5d58c26d77c4537f23fc4cee60f349f8042417cf6f0d5a864b5af36e104b6e8c` | `100,000` | `+38.28%` | `+1.7285` | `-10.71%` | `3.68` | `54.79%` | `99.42%` |
| `fold_3` | `tqc` | `2024` | `trained_models/stage2/fold_3/tqc/tqc_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `3b4812e3642f8d94690e3c573a5b037d0f4806c64c8ee8cb4e1ee5ddeb7c80a2` | `100,000` | `+25.13%` | `+1.2637` | `-12.71%` | `5.07` | `35.31%` | `99.42%` |
| `fold_3` | `tqc` | `2026` | `trained_models/stage2/fold_3/tqc/tqc_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `690ab0f272b3f2f6bdcbdf9015614b30be9121d8d88a5a8df45f794f3a1b65d2` | `100,000` | `+37.75%` | `+1.6562` | `-11.07%` | `6.05` | `27.83%` | `99.43%` |
| `fold_4` | `sac` | `42` | `trained_models/stage2/fold_4/sac/sac_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `d667fe3832bdec71881ca6a7d4468bf271531b5649c3f16ce3c1520e1b8c2f70` | `100,000` | `+14.19%` | `+1.1204` | `-6.19%` | `6.00` | `29.16%` | `99.48%` |
| `fold_4` | `sac` | `2024` | `trained_models/stage2/fold_4/sac/sac_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `1c4bcd25d1a7832e7aced416ee504d9f737e923d10ea2d41333e1d63a08bf443` | `100,000` | `+17.66%` | `+1.2514` | `-9.68%` | `6.51` | `25.43%` | `99.44%` |
| `fold_4` | `sac` | `2026` | `trained_models/stage2/fold_4/sac/sac_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `83743c15a171d4f048dd8dfaf65aa1fb020a228f826182994d6986272bfefc96` | `100,000` | `-4.13%` | `-0.2475` | `-18.16%` | `6.24` | `30.68%` | `99.49%` |
| `fold_4` | `tqc` | `42` | `trained_models/stage2/fold_4/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `a73033a2306e9f98d8b541c4857f4750393b6368b0563f760a504ab742ccd2e6` | `100,000` | `+2.10%` | `+0.2274` | `-9.48%` | `6.55` | `26.18%` | `99.42%` |
| `fold_4` | `tqc` | `2024` | `trained_models/stage2/fold_4/tqc/tqc_s2024_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `a8bde14851d1841e1695741fd6b4b32957cb0bd41095dbdade4ba3d44f771bed` | `100,000` | `-0.68%` | `+0.0412` | `-13.87%` | `5.89` | `31.51%` | `99.51%` |
| `fold_4` | `tqc` | `2026` | `trained_models/stage2/fold_4/tqc/tqc_s2026_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip` | `7453bb4ccd5fb41faa9074eb19579a8333e25ee3a5f0becaba8b2095835c03bd` | `100,000` | `-4.99%` | `-0.2778` | `-16.31%` | `6.38` | `28.13%` | `99.45%` |

---

## 4. P3 比例简单门限逐折冻结台账（`T30`，`notional_ratio_v1`）

按 `handoff_stage2_p3_pilot_v1.md` 第二步，复用每折 6 个 P4 正式 `SAC / TQC` 模型执行无门限与 `a_min ∈ {0.05, 0.10, 0.20}` 配对验证回放（每折 24 条、四折共 **96 条**验证记录），按 G2A 预登记规则 `p3_stage2_simple_closed_loop_v1`（6 模型 Sharpe 完整有效、单种子 `active_trade_days >= 1`、`mean_exposure >= 5%`、`rejection_rate ∈ [5%, 85%]`，按 6 模型验证 Sharpe 均值选优，并列 `1e-9` 取较小 `a_min`）冻结于 [config/simple_threshold_frozen_stage2.json](../../config/simple_threshold_frozen_stage2.json)：

### 4.1 四折冻结简单门限总表（供 P5 `G3 / T32` 直接消费）

| 折次 | 选优状态 | 最终冻结门限 | `threshold_condition_id` | 6 模型平均验证 Sharpe（无门限 → 冻结门限 / 配对差） | 原始汇总表路径 | 复核报告路径 | 确认日期 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fold_1` | `selected` | **`a_min = 0.20`** | `simple-e86c118a3e74` | `-0.1190` → **`-0.0160`** (`+0.1030`) | `results/p3_pair/main/fold_1/summary.csv` | `results/p3_pair/main/fold_1/review.json` | `2026-12-16` |
| `fold_2` | `selected` | **`a_min = 0.10`** | `simple-cb04e412a030` | `+0.0618` → **`-0.0450`** (`-0.1068`) | `results/p3_pair/main/fold_2/summary.csv` | `results/p3_pair/main/fold_2/review.json` | `2026-12-16` |
| `fold_3` | `selected` | **`a_min = 0.20`** | `simple-e86c118a3e74` | `+1.5744` → **`+1.5295`** (`-0.0448`) | `results/p3_pair/main/fold_3/summary.csv` | `results/p3_pair/main/fold_3/review.json` | `2026-12-16` |
| `fold_4` | `selected` | **`a_min = 0.20`** | `simple-e86c118a3e74` | `+0.3525` → **`+0.3623`** (`+0.0098`) | `results/p3_pair/main/fold_4/summary.csv` | `results/p3_pair/main/fold_4/review.json` | `2026-12-16` |

### 4.2 四折全部 12 组简单门限候选有效性、拒绝率区间与判定原因明细

| 折次 | 候选 `a_min` | `condition_id` | 6 模型平均 Sharpe | 6 模型单种子拒绝率范围 | 6 模型平均仓位范围 | 活跃交易日范围 | 有效性判定与原因 |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| `fold_1` | `0.05` | `simple-51777ca2337c` | `-0.1063` | `2.90% ~ 3.72%` | `99.37% ~ 99.57%` | `192 ~ 223` | 剔除（部分或全部种子拒绝率 `<5%`） |
| `fold_1` | `0.10` | `simple-cb04e412a030` | `-0.0827` | `6.31% ~ 7.36%` | `99.37% ~ 99.57%` | `194 ~ 217` | 合格候选（均值次优） |
| `fold_1` | `0.20` | `simple-e86c118a3e74` | `-0.0160` | `12.22% ~ 14.83%` | `99.36% ~ 99.57%` | `179 ~ 214` | **已选中冻结** |
| `fold_2` | `0.05` | `simple-51777ca2337c` | `+0.0218` | `2.67% ~ 2.99%` | `99.33% ~ 99.48%` | `172 ~ 210` | 剔除（部分或全部种子拒绝率 `<5%`） |
| `fold_2` | `0.10` | `simple-cb04e412a030` | `-0.0450` | `5.28% ~ 6.54%` | `99.33% ~ 99.48%` | `174 ~ 208` | **已选中冻结** |
| `fold_2` | `0.20` | `simple-e86c118a3e74` | `-0.0663` | `11.46% ~ 13.23%` | `99.31% ~ 99.47%` | `164 ~ 202` | 合格候选（均值次优） |
| `fold_3` | `0.05` | `simple-51777ca2337c` | `+1.5182` | `2.60% ~ 2.99%` | `99.34% ~ 99.50%` | `167 ~ 210` | 剔除（部分或全部种子拒绝率 `<5%`） |
| `fold_3` | `0.10` | `simple-cb04e412a030` | `+1.5222` | `5.58% ~ 6.16%` | `99.34% ~ 99.50%` | `174 ~ 210` | 合格候选（均值次优） |
| `fold_3` | `0.20` | `simple-e86c118a3e74` | `+1.5295` | `11.19% ~ 12.32%` | `99.32% ~ 99.49%` | `173 ~ 204` | **已选中冻结** |
| `fold_4` | `0.05` | `simple-51777ca2337c` | `+0.3742` | `3.23% ~ 3.71%` | `99.42% ~ 99.51%` | `205 ~ 226` | 剔除（部分或全部种子拒绝率 `<5%`） |
| `fold_4` | `0.10` | `simple-cb04e412a030` | `+0.3383` | `6.23% ~ 7.42%` | `99.42% ~ 99.51%` | `198 ~ 220` | 合格候选（均值次优） |
| `fold_4` | `0.20` | `simple-e86c118a3e74` | `+0.3623` | `12.79% ~ 14.97%` | `99.40% ~ 99.51%` | `194 ~ 215` | **已选中冻结** |

---

## 5. P4 闭环 Critic 门限逐折冻结台账（`T30`，`critic_delta_v1`）

按 G2A 预登记闭环规则 `p4_val_closed_loop_v2`（3 种子无全空仓、`mean_exposure >= 5%`、`active_trade_sessions >= 1`、单种子 `vector_rejection_rate <= 85%`、3 种子平均 `vector_rejection_rate >= 5%`）在 `fold_1..fold_4` × `{SAC, TQC}` 上独立冻结 8 组 Critic 门限，固化于 [config/critic_threshold_frozen_stage2.json](../../config/critic_threshold_frozen_stage2.json)：

### 5.1 八组正式冻结 Critic 门限参数总表（供 P5 `G3 / T32` 直接消费）

| 折次 | 算法 | `summary` 口径 | 冻结 `delta_threshold` | `condition_id` | 3 种子平均 Sharpe（无门限 → 冻结 / 配对差） | 3 种子平均收益（无门限 → 冻结） | 平均整向量拒绝率 | 平均仓位 | 审计报告路径 | 确认日期 |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- |
| `fold_1` | `SAC` | `min_q` | **`+0.03514`** | `critic-540c8e8a7d53` | `-0.2753` → **`-0.2562`** (`+0.0190`) | `-6.95%` → **`-6.54%`** | `22.22%` | `99.34%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_1_sac.json` | `2026-12-16` |
| `fold_1` | `TQC` | `truncated_quantile_mean` | **`+0.00000`** | `critic-5d94fa21f2bd` | `+0.0372` → **`-0.0199`** (`-0.0570`) | `-1.71%` → **`-2.91%`** | `7.65%` | `99.30%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_1_tqc.json` | `2026-12-16` |
| `fold_2` | `SAC` | `min_q` | **`+0.93198`** | `critic-1cbba8fbcb5d` | `+0.1962` → **`+0.0921`** (`-0.1042`) | `+2.75%` → **`+0.51%`** | `81.39%` | `88.27%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_2_sac.json` | `2026-12-16` |
| `fold_2` | `TQC` | `truncated_quantile_mean` | **`+0.69124`** | `critic-04c84c171536` | `-0.0726` → **`-0.1876`** (`-0.1150`) | `-1.91%` → **`-1.80%`** | `73.30%` | `89.01%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_2_tqc.json` | `2026-12-16` |
| `fold_3` | `SAC` | `min_q` | **`+0.01773`** | `critic-baf6611761aa` | `+1.5993` → **`+1.6123`** (`+0.0131`) | `+35.96%` → **`+35.49%`** | `16.16%` | `99.15%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_3_sac.json` | `2026-12-16` |
| `fold_3` | `TQC` | `truncated_quantile_mean` | **`+0.06580`** | `critic-4f7d43d57057` | `+1.5495` → **`+1.5474`** (`-0.0021`) | `+33.72%` → **`+33.69%`** | `8.23%` | `99.42%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_3_tqc.json` | `2026-12-16` |
| `fold_4` | `SAC` | `min_q` | **`+0.19113`** | `critic-3e21e3a91f5a` | `+0.7081` → **`+0.7899`** (`+0.0818`) | `+9.24%` → **`+10.08%`** | `47.70%` | `99.14%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_4_sac.json` | `2026-12-16` |
| `fold_4` | `TQC` | `truncated_quantile_mean` | **`+0.55006`** | `critic-3d3ec8b0b44d` | `-0.0031` → **`+0.6102`** (`+0.6133`) | `-1.19%` → **`+7.47%`** | `74.86%` | `94.38%` | `results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_4_tqc.json` | `2026-12-16` |

### 5.2 全部 40 组评估候选闭环入场状态与淘汰原因明细

| 折次 | 算法 | 候选 `delta_threshold` | `condition_id` | 3种子平均 Sharpe | 3种子平均收益 | 平均拒绝率 | 平均仓位 | 首日拒单种子 (`day0_rejected`) | 延迟入场种子 (`delayed_entry`) | 全空仓种子 (`full_cash`) | 闭环选优判定 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `fold_1` | `sac` | `+0.03514` | `critic-540c8e8a7d53` | `-0.2562` | `-6.54%` | `22.22%` | `99.34%` | `[]` | `[]` | `[]` | **已选中冻结** |
| `fold_1` | `sac` | `+0.00000` | `critic-cf9361ab1aa8` | `-0.2840` | `-7.22%` | `19.62%` | `99.34%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_1` | `sac` | `+0.61420` | `critic-c95e98783f69` | `-0.2983` | `-7.36%` | `78.21%` | `98.04%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_1` | `sac` | `-0.24879` | `critic-d3f4f296beab` | `-0.3099` | `-7.61%` | `7.07%` | `99.40%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_1` | `sac` | `+0.33926` | `critic-172e5096b9f9` | `-0.4236` | `-9.33%` | `52.53%` | `98.94%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_1` | `tqc` | `+0.00000` | `critic-5d94fa21f2bd` | `-0.0199` | `-2.91%` | `7.65%` | `99.30%` | `[42]` | `[42]` | `[]` | **已选中冻结** |
| `fold_1` | `tqc` | `-0.04062` | `critic-953001097ade` | `-0.0921` | `-4.10%` | `5.77%` | `99.30%` | `[42]` | `[42]` | `[]` | 合格候选 |
| `fold_1` | `tqc` | `+0.35916` | `critic-d68ab0263c7b` | `-0.1079` | `-4.15%` | `49.64%` | `98.48%` | `[42]` | `[42]` | `[]` | 合格候选 |
| `fold_1` | `tqc` | `+0.53948` | `critic-1511a37b119f` | `-0.1444` | `-3.78%` | `78.50%` | `97.99%` | `[42, 2026]` | `[42, 2026]` | `[]` | 合格候选 |
| `fold_1` | `tqc` | `+0.16473` | `critic-1ef2f71edb8e` | `-0.1745` | `-5.77%` | `19.77%` | `99.29%` | `[42]` | `[42]` | `[]` | 合格候选 |
| `fold_2` | `sac` | `+0.93198` | `critic-1cbba8fbcb5d` | `+0.0921` | `+0.51%` | `81.39%` | `88.27%` | `[42, 2024, 2026]` | `[42, 2024, 2026]` | `[]` | **已选中冻结** |
| `fold_2` | `sac` | `-0.23440` | `critic-a6742f2336ab` | `+0.0374` | `-0.04%` | `5.92%` | `99.37%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_2` | `sac` | `+0.04912` | `critic-7ffc7c8dbb0e` | `-0.0063` | `-0.87%` | `18.04%` | `99.07%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_2` | `sac` | `+0.00000` | `critic-cf9361ab1aa8` | `-0.0752` | `-1.90%` | `16.59%` | `99.07%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_2` | `sac` | `+0.43811` | `critic-a78fa8ad5855` | `-0.1302` | `-3.03%` | `50.79%` | `98.25%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_2` | `tqc` | `+0.69124` | `critic-04c84c171536` | `-0.1876` | `-1.80%` | `73.30%` | `89.01%` | `[42, 2024, 2026]` | `[42, 2024, 2026]` | `[]` | **已选中冻结** |
| `fold_2` | `tqc` | `+0.44029` | `critic-d4aa95584211` | `-0.2291` | `-2.91%` | `45.89%` | `95.28%` | `[42, 2024, 2026]` | `[42, 2024, 2026]` | `[]` | 合格候选 |
| `fold_2` | `tqc` | `+0.10092` | `critic-413eb5da1d39` | `-0.3183` | `-5.26%` | `8.08%` | `99.28%` | `[2024]` | `[2024]` | `[]` | 合格候选 |
| `fold_2` | `tqc` | `+0.26231` | `critic-bfd46eee7bbb` | `-0.5535` | `-8.05%` | `21.21%` | `98.57%` | `[42, 2024]` | `[42, 2024]` | `[]` | 合格候选 |
| `fold_2` | `tqc` | `+0.00000` | `critic-5d94fa21f2bd` | `-0.2173` | `-4.01%` | `2.02%` | `99.44%` | `[]` | `[]` | `[]` | 剔除: `insufficient_mean_rejection_below_0.05(got=0.020202020202020204)` |
| `fold_3` | `sac` | `+0.01773` | `critic-baf6611761aa` | `+1.6123` | `+35.49%` | `16.16%` | `99.15%` | `[42]` | `[42]` | `[]` | **已选中冻结** |
| `fold_3` | `sac` | `+0.00000` | `critic-cf9361ab1aa8` | `+1.5511` | `+33.64%` | `15.58%` | `99.23%` | `[42]` | `[42]` | `[]` | 合格候选 |
| `fold_3` | `sac` | `-0.25044` | `critic-e7852407ea6a` | `+1.5422` | `+34.20%` | `5.34%` | `99.40%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_3` | `sac` | `+0.85818` | `critic-39460556d688` | `+1.4464` | `+29.28%` | `80.52%` | `95.85%` | `[42, 2026]` | `[42, 2026]` | `[]` | 合格候选 |
| `fold_3` | `sac` | `+0.39909` | `critic-5cad2aac7ee3` | `+1.3588` | `+27.69%` | `43.15%` | `97.46%` | `[42, 2026]` | `[42, 2026]` | `[]` | 合格候选 |
| `fold_3` | `tqc` | `+0.06580` | `critic-4f7d43d57057` | `+1.5474` | `+33.69%` | `8.23%` | `99.42%` | `[]` | `[]` | `[]` | **已选中冻结** |
| `fold_3` | `tqc` | `+0.25713` | `critic-91ffd4b2cc78` | `+1.5209` | `+32.62%` | `20.20%` | `99.37%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_3` | `tqc` | `+0.45012` | `critic-592fc8ec6c9d` | `+1.4874` | `+31.06%` | `44.01%` | `98.57%` | `[42]` | `[42]` | `[]` | 合格候选 |
| `fold_3` | `tqc` | `+0.70901` | `critic-3654866e5623` | `+1.1498` | `+24.12%` | `75.76%` | `96.47%` | `[42, 2024]` | `[42, 2024]` | `[]` | 合格候选 |
| `fold_3` | `tqc` | `+0.00000` | `critic-5d94fa21f2bd` | `+1.4982` | `+32.74%` | `4.62%` | `99.42%` | `[]` | `[]` | `[]` | 剔除: `insufficient_mean_rejection_below_0.05(got=0.046176046176046176)` |
| `fold_4` | `sac` | `+0.19113` | `critic-3e21e3a91f5a` | `+0.7899` | `+10.08%` | `47.70%` | `99.14%` | `[42, 2026]` | `[42, 2026]` | `[]` | **已选中冻结** |
| `fold_4` | `sac` | `+0.59423` | `critic-2c860b9a6a31` | `+0.7636` | `+8.96%` | `78.30%` | `96.82%` | `[42, 2024, 2026]` | `[42, 2024, 2026]` | `[]` | 合格候选 |
| `fold_4` | `sac` | `-0.35942` | `critic-5bbcc88f19d5` | `+0.6465` | `+8.31%` | `6.03%` | `99.47%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_4` | `sac` | `+0.01562` | `critic-95e3ffb3972f` | `+0.4909` | `+5.99%` | `29.74%` | `99.47%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_4` | `sac` | `+0.00000` | `critic-cf9361ab1aa8` | `+0.4737` | `+5.75%` | `28.16%` | `99.47%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_4` | `tqc` | `+0.55006` | `critic-3d3ec8b0b44d` | `+0.6102` | `+7.47%` | `74.86%` | `94.38%` | `[2024, 2026]` | `[2024, 2026]` | `[]` | **已选中冻结** |
| `fold_4` | `tqc` | `+0.18220` | `critic-7a1907ca8b9b` | `+0.1553` | `+1.06%` | `19.83%` | `98.58%` | `[2026]` | `[2026]` | `[]` | 合格候选 |
| `fold_4` | `tqc` | `+0.33370` | `critic-32e97cee9906` | `+0.1430` | `+0.79%` | `44.11%` | `96.94%` | `[2026]` | `[2026]` | `[]` | 合格候选 |
| `fold_4` | `tqc` | `+0.00000` | `critic-5d94fa21f2bd` | `+0.0581` | `-0.21%` | `6.32%` | `99.46%` | `[]` | `[]` | `[]` | 合格候选 |
| `fold_4` | `tqc` | `-0.01448` | `critic-df4a3de47079` | `+0.0435` | `-0.44%` | `6.03%` | `99.46%` | `[]` | `[]` | `[]` | 合格候选 |

---

## 6. 年度重置等权基线与 P5 正式测试（`T31 / T32`）复现入口

### 6.1 P5 在 `G3` 双冻结后生成四折测试集年度重置等权基线

```powershell
foreach ($fold in 'fold_1','fold_2','fold_3','fold_4') {
    $data = "datasets/sse48_stage2/$fold"
    python scripts/run_equal_weight_baseline.py --split test --data "$data/trade_data.csv" --benchmark "$data/test_index.csv" --train-config config/train_model_stage2_p4.json --output-root results/stage2_test/equal_weight --output-name $fold --suspension-policy defer_reserved_cash --unit-mode integer_virtual_units
}
```

### 6.2 P5 在 `T32` 调用冻结简单门限与冻结 Critic 门限的测试集回放示例

```powershell
# 1) 对获选 SAC/TQC 模型叠加该折冻结简单门限（以 fold_1 冻结 a_min=0.20 为例）
python scripts/backtest.py run `
  --model <selected_sac_or_tqc_model.zip> `
  --data datasets/sse48_stage2/fold_1/trade_data.csv `
  --benchmark datasets/sse48_stage2/fold_1/test_index.csv `
  --baseline equal_weight=results/stage2_test/equal_weight/fold_1/account_value.csv `
  --split test --threshold-mode simple `
  --threshold-config '{"rule":"notional_ratio_v1","a_min":0.2}'

# 2) 对获选 SAC/TQC 模型叠加该折对应算法的冻结 Critic 门限（以 fold_4 TQC 冻结 delta=0.55006 为例）
python scripts/backtest.py run `
  --model trained_models/stage2/fold_4/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip `
  --data datasets/sse48_stage2/fold_4/trade_data.csv `
  --benchmark datasets/sse48_stage2/fold_4/test_index.csv `
  --baseline equal_weight=results/stage2_test/equal_weight/fold_4/account_value.csv `
  --split test --threshold-mode critic `
  --threshold-config '{"rule":"critic_delta_v1","summary":"truncated_quantile_mean","delta_threshold":0.55006}'
```

---

## 7. 审计留痕与未解决异常说明

1. **未解决阻断异常**：**无**（48 个正式模型、4 折简单门限、8 组 Critic 门限均无缺项或选优失败，且 4 折 12 模型 `summarize_runs` 跨角色可比性校验 100% 通过）。
2. **训练暂停留痕**：执行过程中按人工节奏控制暂停过后台进程，未完成的中间目录已清理或按审计规范标记 `"status": "failed"`（`CanceledError`），正式 `candidates.csv` 与 `t29_formal_registry.json` 引用的 48 个正式模型均为完整单次跑完的 `main` 产物，未使用任何额外种子或挑选重跑。
3. **非阻断结构性观察记录**：
   - `a_min = 0.05` 在四折 SAC/TQC 正式模型上的单股日拒绝率约为 `2.8%–4.5%`（略低于 G2A 预登记的 `5%` 有效过滤下限），因此四折简单门限均在有效区间 `[5%, 85%]` 内的 `(0.1, 0.2)` 中选出；
   - `SAC / TQC` 无门限 `Effective N` 稳定在 `~4–6.5`（低于 `PPO / RecurrentPPO` 的 `~15–29`），系冻结环境买单贪心现金分配与连续确定性策略共同作用的结构特征，已在第 2 节完整登记。
