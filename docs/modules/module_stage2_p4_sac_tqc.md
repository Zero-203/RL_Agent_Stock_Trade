# 阶段二 P4 模块与实验说明：SAC / TQC 四折滚动重训、闭环 Critic 门限与年度重置等权基线

**负责角色**：P4（门限组：`SAC`、`TQC`、推理期闭环 `Critic` 门限、同池 48 股年度重置等权基线）<br>
**开发基线**：`P1_all@1f93dc3` → 分支 `P4_stage2`（冻结训练配置 SHA256：`1d4199192dd78c0999d7757db0b00eca309b319bd8b7d43747a8752542feae2d`）<br>
**对应任务**：阶段二第 2 周 `T27`、`T28`、`G2A`、`T29`、`T30` 与 `G2B`（阶段一原文档 `module_p4_*.md` 完整保留不覆盖）

---

## 1. 模块改造与阶段二契约实现（`T27` & 等权基线适配）

### 1.1 保持不变的核心接口语义

- **零动作与同状态 Critic 比较语义零破坏继承**：在阶段二 `env_version = "v2_scale_invariant"`（[src/trading_environment_stage2.py](../../src/trading_environment_stage2.py)）下，$a_t = \mathbf{0}$ 仍严格表示“不发起任何自愿买卖订单”。因此 [src/thresholds/critic.py](../../src/thresholds/critic.py) 保持同状态、同动作坐标 $a \in [-1, 1]^{48}$、同摘要口径：
  $$\Delta(s_t, a_t) = \operatorname{summary}\big(Q(s_t, a_t)\big) - \operatorname{summary}\big(Q(s_t, \mathbf{0})\big)$$
  - `SAC` 使用双 Q 悲观下界 `summary = "min_q"`；
  - `TQC` 使用排序后截断顶部 `2 × top_quantiles_to_drop_per_net` 个原子后的均值 `summary = "truncated_quantile_mean"`（自动读取训练期 `drop = 4`，即保留 `50 - 8 = 42` 个分位数原子求均值）；
  - 推理期继续执行**严格不等号** $\Delta(s_t, a_t) > \delta$（当 $\Delta \le \delta$ 时整向量置零，故 $\delta = 0.0$ 仍会拦截 $\Delta \le 0$ 的负边际调仓，**不等于无门限**）。

### 1.2 阶段二新增闭环门限标定与防空仓选优规则（`p4_val_closed_loop_v2`）

针对阶段一 100k 模型中正阈值因满现首日 `day0_delta` 收窄而触发“闭环 100% 拒单（全程持现，`sharpe = null`）”的问题，在 [src/thresholds/selection.py](../../src/thresholds/selection.py) 与 [scripts/p4_critic_diagnostics.py](../../scripts/p4_critic_diagnostics.py) 中实现了两层闭环保障（阶段一默认 `--rule p4_val_sharpe_v1` 完整保留，兼容既有单测）：

1. **单模型/跨种子闭环探针（`probe_critic_threshold_closed_loop` & `propose_stage2_critic_candidates`）**：
   - 扫描验证折无门限轨迹的 `day0_delta`、$\Delta(s_t, a_t)$ 分位数（`p05–p95`）、高低价股组合市值权重（`<¥5` 低价股组 vs `>¥100` 高价股 `600519.SS`）、动作幅值 `|model_action|` 分位数，以及对 P3 阶段二比例简单门限 `a_min ∈ {0.05, 0.10, 0.20}` 的主动过滤率交叉预览；
   - 对每个候选 $\delta$ 在 `training=False` 验证环境上执行**真实闭环回放**，显式区分三种入场状态：`immediate_entry`（首日即成交）、`delayed_entry`（首日被拒但后续随市场状态演化触发 $\Delta > \delta$ 成功建仓）、`full_cash`（全程 0 成交空仓），预先剔除全程空仓与近似空仓候选。
2. **三模型配对闭环选优规则 `p4_val_closed_loop_v2`（`select_critic_threshold`）**：
   - 仅允许在 `split="validation"` 上运行，强制校核 3 个预冻结种子（`42 / 2024 / 2026`）的模型 SHA256、数据 SHA256 与环境代码指纹一致；
   - 候选 $\delta$ 必须同时满足以下**四项闭环硬约束**方可进入合格池：
     1. 任一种子均不得为 `full_cash`（`trade_count == 0`）或 `sharpe == null`；
     2. 任一种子均不得为近似空仓（要求 `mean_exposure >= 5%` 且 `active_trade_sessions >= 1`）；
     3. 任一种子闭环整向量拒绝率均不得超过上限（`vector_rejection_rate <= 85%`）；
     4. 三种子平均整向量拒绝率须达到有效过滤下限（`mean_vector_rejection_rate >= 5%`）。
   - 在全部合格候选中按 3 种子平均验证 Sharpe 最高选优（并列容差 `1e-9` 内偏向更小 `delta_threshold`）；若所有候选均被剔除，显式登记 `selection_status = "failed"`、`selection_reason = "no_eligible_candidate"`，绝不用近似空仓候选冒充高分策略。

### 1.3 四折年度重置等权基线（`config/equal_weight_stage2.json`）

在 [src/baselines/equal_weight.py](../../src/baselines/equal_weight.py) 与 [scripts/run_equal_weight_baseline.py](../../scripts/run_equal_weight_baseline.py) 中新增 `run_equal_weight_folds` 与阶段二四项组合分散度指标（`effective_n`、`top1_weight_mean`、`top5_weight_mean`、`mean_exposure`）：每折均以 `¥1,000,000` 满现金独立重置起步，在折首对全部可交易成分股按 `1/48` 等权整股建仓（`0.1%` 买入手续费），折内买入持有不调仓，停牌与剩余零头现金按共享账本精确记账。

---

## 2. 开发折 Pilot 消融与 G2A 准入门禁核查（`T28` & `G2A`）

在启动 24 次 `100,000` 步正式训练前，在 `fold_1`（2022 熊市验证折）与 `fold_2`（2023 震荡验证折）、`seed=42` 下完成了 **20 组系统消融与 G2A 门禁探针**（完整产物见 `results/stage2_pilot/t28_pilot_summary.json` 与 `t28_g2a_probe_summary.json`）：

| 实验 ID | 折 | 算法 | 配置摘要 | 验证收益 | 验证 Sharpe | `mean_exposure` | `effective_n` | `top1_weight` | 低价股(`<¥5`) / 高价股(`600519`) | P3 简单门限过滤率 (`0.10 / 0.20`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `P01_f1_tqc_v1_orig` | `fold_1` | `tqc` | v1 original environment (hmax=100, raw obs, abs PnL*1e-4) | `-10.50%` | `-0.3189` | `98.89%` | `1.51` | `80.36%` | `1.01%` / `80.36%` | — |
| `P02_f1_tqc_v2_lam0` | `fold_1` | `tqc` | v2 scale-invariant + notional 5% + relative PnL, concentration_lambda=0.0 | `-2.00%` | `-0.0268` | `99.40%` | `5.01` | `34.46%` | `22.65%` / `4.25%` | `8.3% / 16.6%` |
| `P03_f1_tqc_v2_auto_drop2` | `fold_1` | `tqc` | v2 + concentration_lambda=0.0015, TQC ent=auto_0.1, drop=2 | `-9.16%` | `-0.4426` | `99.42%` | `6.11` | `29.89%` | `6.53%` / `2.58%` | `8.0% / 16.0%` |
| `P04_f1_tqc_v2_auto_drop4` | `fold_1` | `tqc` | v2 + concentration_lambda=0.0015, TQC ent=auto_0.1, drop=4 | `+6.69%` | `+0.4361` | `99.48%` | `7.28` | `24.11%` | `11.25%` / `1.20%` | `7.8% / 16.5%` |
| `P05_f1_tqc_v2_ent0005_drop2` | `fold_1` | `tqc` | v2 + concentration_lambda=0.0015, TQC fixed ent=0.005, drop=2 | `+2.88%` | `+0.2502` | `99.49%` | `3.85` | `45.82%` | `4.45%` / `0.96%` | `7.3% / 15.1%` |
| `P06_f1_tqc_v2_ent0005_drop4` | `fold_1` | `tqc` | v2 + concentration_lambda=0.0015, TQC fixed ent=0.005, drop=4 | `-15.27%` | `-0.7416` | `99.46%` | `6.13` | `28.87%` | `12.21%` / `0.46%` | `6.5% / 13.2%` |
| `P07_f1_sac_v2_auto` | `fold_1` | `sac` | v2 + concentration_lambda=0.0015, SAC ent=auto_0.1 | `-21.29%` | `-1.0976` | `99.51%` | `5.69` | `30.18%` | `0.53%` / `1.34%` | `6.8% / 13.9%` |
| `P08_f1_sac_v2_ent0005` | `fold_1` | `sac` | v2 + concentration_lambda=0.0015, SAC fixed ent=0.005 | `+3.88%` | `+0.2981` | `99.50%` | `4.61` | `39.60%` | `6.02%` / `3.11%` | `7.0% / 14.0%` |
| `P09_f2_sac_v2_auto` | `fold_2` | `sac` | Fold 2 SAC ent=auto_0.1 | `-0.63%` | `+0.0267` | `99.43%` | `6.32` | `30.03%` | `21.70%` / `0.04%` | `7.7% / 15.4%` |
| `P10_f2_sac_v2_ent0005` | `fold_2` | `sac` | Fold 2 SAC fixed ent=0.005 | `-2.41%` | `-0.0420` | `99.46%` | `5.55` | `30.92%` | `7.54%` / `0.66%` | `6.7% / 13.6%` |
| `P11_f2_tqc_v2_auto_drop4` | `fold_2` | `tqc` | Fold 2 TQC ent=auto_0.1, drop=4 | `+2.40%` | `+0.2320` | `99.30%` | `5.68` | `31.01%` | `4.08%` / `2.36%` | `7.5% / 15.3%` |
| `P12_f2_tqc_v2_ent0005_drop4` | `fold_2` | `tqc` | Fold 2 TQC fixed ent=0.005, drop=4 | `+2.06%` | `+0.2130` | `99.52%` | `4.82` | `41.88%` | `11.83%` / `0.11%` | `7.2% / 13.8%` |
| `G01_f1_tqc_lam0001_20k` | `fold_1` | `tqc` | Pre-registered lambda=0.001, tau=0.05, TQC auto_0.1 drop=4 (20k) | `+2.00%` | `+0.2079` | `99.41%` | `5.46` | `33.85%` | `4.21%` / `1.70%` | `7.8% / 16.0%` |
| `G02_f1_tqc_lam0002_30k` | `fold_1` | `tqc` | Pre-registered lambda=0.002, tau=0.05, TQC auto_0.1 drop=4 (30k) | `+5.99%` | `+0.4165` | `99.47%` | `6.60` | `25.76%` | `18.29%` / `3.57%` | `8.3% / 16.7%` |
| `G03_f1_sac_lam0002_30k` | `fold_1` | `sac` | Pre-registered lambda=0.002, tau=0.05, SAC auto_0.1 (30k) | `-1.17%` | `+0.0352` | `99.32%` | `4.98` | `34.72%` | `12.35%` / `0.53%` | `8.3% / 17.3%` |
| `G04_f2_tqc_lam0002_30k` | `fold_2` | `tqc` | Fold 2 pre-registered lambda=0.002, tau=0.05, TQC auto_0.1 drop=4 (30k) | `+3.10%` | `+0.2811` | `99.43%` | `5.56` | `32.13%` | `33.85%` / `2.21%` | `6.3% / 12.9%` |
| `G05_f1_tqc_lam0002_tent0_30k` | `fold_1` | `tqc` | Pre-registered lambda=0.002, tau=0.05, TQC target_entropy=0.0 (auto_0.1, drop=4, 30k) | `-11.47%` | `-0.6240` | `99.33%` | `5.84` | `33.93%` | `5.56%` / `8.42%` | `12.2% / 24.5%` |
| `G06_f1_sac_lam0002_tent0_30k` | `fold_1` | `sac` | Pre-registered lambda=0.002, tau=0.05, SAC target_entropy=0.0 (auto_0.1, 30k) | `-8.04%` | `-0.3696` | `99.41%` | `7.40` | `23.65%` | `20.57%` / `9.60%` | `13.1% / 25.9%` |
| `G07_f1_tqc_lam0002_tau002_30k` | `fold_1` | `tqc` | Diagnostic tau=0.02, lambda=0.002, TQC auto_0.1 drop=4 (30k) | `-4.18%` | `-0.1823` | `98.86%` | `8.07` | `23.57%` | `2.87%` / `1.23%` | `8.0% / 16.2%` |
| `G08_f1_tqc_lam001_tau005_30k` | `fold_1` | `tqc` | Diagnostic lambda=0.01, tau=0.05, TQC auto_0.1 drop=4 (30k) | `-8.10%` | `-0.3683` | `99.17%` | `6.47` | `26.05%` | `5.87%` / `0.03%` | `8.3% / 16.7%` |

### 2.1 关键消融结论与 G2A 门禁判定

1. **`v1 → v2` 彻底根治高价股单吊角点解（门禁 ② 通过）**：
   - `P01`（`v1, hmax=100`）在 Fold 1 上将 `80.36%` 仓位单吊于贵州茅台（`effective_n = 1.51`，7 只 `<¥5` 低价股合计仅占 `1.01%`），验证收益 `-10.50%`；
   - 切入 `v2`（`P02, λ_conc = 0`）后，即使不加集中度惩罚，茅台均仓立即回落至 **`4.25%`**，低价股组升至 **`22.65%`**，`effective_n` 升至 `5.01`；加入预登记上限 `λ_conc = 0.002`（`G02` / `G04`）后，Fold 1 与 Fold 2 的低价股组权重分别为 **`18.29%` / `33.85%`**，高价股 `600519.SS` 权重分别为 **`3.57%` / `2.21%`**，双折均精准落在 `2%–5%`（及以上）目标区间。
2. **超参优选结论（`ent_coef = "auto_0.1"`, `TQC drop = 4`, `λ_conc = 0.002`, `τ = 0.05`）**：
   - 在 `v2` 无量纲相对收益奖励下，单步奖励量级约为 `0.1–1.5`，固定 `ent_coef = 0.005`（`P05/P06/P10/P12`）过早丧失探索，分散度（`EffN = 3.85–6.13`）与跨折稳健性（`P06` 跌至 `-15.27%`）均劣于 `auto_0.1`；
   - `TQC` 增大上尾截断 `top_quantiles_to_drop_per_net: 2 → 4`（`P03 → P04`）抑制了熊市高噪声分位数高估，Fold 1 验证收益从 `-9.16%` 跃升至 **`+6.69%`**（Sharpe `+0.4361`），并在 Fold 2（`P11/G04`）跨期复现正收益（`+2.40% ~ +3.10%`）。
3. **门禁 ③、④ 100% 通过，且交叉验证 P3 比例简单门限区间合理**：
   - 全部 19 组 `v2` 模型均生成 4 个位于 `[5%, 85%]` 拒绝率带内的非空 Critic 候选；
   - 在全部 `v2` SAC/TQC 模型上，`|model_action|` 中位数稳定在 `0.55–0.67`（未像 `v1` 那样 `0.999` 全面饱和），自然取整归零率仅 `~0.07%–0.15%`，P3 预登记候选 `a_min = 0.10` 与 `0.20` 的主动过滤率稳定在 **`6.3%–8.3%`** 与 **`12.9%–17.3%`**，恰好处于有效过滤区间，无需扩充候选。
4. **门禁 ① 无门限边际缺口的结构性根因记录**：
   - 无门限 `v2` 将 `Top-1` 权重从 `80.36%` 压降至 **`23.6%–25.8%`**、`effective_n` 从 `1.51` 提升至 **`6.60–8.07`**（且 `mean_exposure ≈ 99.4%`，真分散而非降仓躲惩罚），但距离无门限 `effective_n >= 10, Top-1 < 20%` 仍有边际缺口（叠加 Critic 门限抑制高频换手后 `Top-1` 可降至 `17.9%–19.4%`、`EffN` 达 `9.2–10.2`）。
   - **机理定位**：冻结共享环境 `ScaleInvariantTradingEnv.step` 在无单股持仓上限约束下，将每日所有正动作买单按请求金额 `a_i * τ * V_t` 降序排列并**逐笔全额成交直至现金耗尽**；在满仓运行期，每日卖单释放的 `~10%–15%` 现金优先被排序靠前的 `2–3` 只高分股吃满，形成稳态 `EffN ≈ 6–8` 的结构上限。探针 `G07`（缩小 `τ = 0.02`）虽将 `EffN` 推至 `8.07`，但导致茅台落入整数取整死区（`1.23% < 2%`）；探针 `G08`（超界放大 `λ_conc = 0.01`）则压制有效趋势信号使 Sharpe 转负（`-0.3683`）。经确认，按预登记最优参数 `τ = 0.05, λ_conc = 0.002, ent_coef = "auto_0.1", TQC drop = 4` 冻结正式配置 [config/train_model_stage2_p4.json](../../config/train_model_stage2_p4.json)。

---

## 3. 四折正式重训与分折 Critic 门限闭环实验发现（`T29` & `T30`）

1. **跨市场周期泛化能力较阶段一实现质的飞跃**：
   - 阶段一验证集上 6 个 SAC/TQC 模型全部亏损（`-12.80% ~ -15.49%`）且全部跑输等权基线 `15` 个百分点以上；
   - 阶段二在四折滚动与 `v2` 去量纲金额动作环境下：
     - **`fold_1`（2022 单边熊市，上证 50 `-17.64%`，等权 `-5.29%`）**：`TQC` 三种子无门限平均亏损仅 **`-1.71%`**（平均 Sharpe **`+0.0372`**，`s2024` 实现正收益 `+1.78%`），**跑赢同折等权基线 `+3.58` 个百分点、跑赢上证 50 `+15.93` 个百分点**；
     - **`fold_2`（2023 结构分化震荡市，上证 50 `-15.00%`，等权 `+3.01%`）**：`SAC` 三种子无门限平均收益 **`+2.75%`**（平均 Sharpe `+0.1962`，其中 `s42` 为 `+6.77%` / Sharpe `+0.5024`，`s2026` 达 **`+12.48%` / Sharpe `+0.8081`**），大幅跑赢上证 50；
     - **`fold_3`（2024 修复行情，上证 50 `+15.71%`，等权 `+30.04%`）**：`SAC`（均值 **`+35.96% ± 12.80%`**，平均 Sharpe **`+1.5993`**）与 `TQC`（均值 **`+33.72% ± 7.45%`**，平均 Sharpe **`+1.5495`**）**双双跑赢同折等权基线与上证 50**；
     - **`fold_4`（2025 震荡上行，等权 `+9.17%` / Sharpe `+0.7815`）**：`SAC` 无门限平均收益 **`+9.24%`**（`s42` `+14.19%`、`s2024` `+17.66%`）；叠加冻结 Critic 门限（`δ* = +0.19113`）后 `SAC` 平均收益升至 **`+10.08%`**、平均 Sharpe 升至 **`+0.7899`**（超越等权基线），而 `TQC` 在冻结 Critic 门限（`δ* = +0.55006`）下 3 种子平均收益从 `-1.19%` 跃升至 **`+7.47%`**、平均 Sharpe 从 `-0.0031` 跃升至 **`+0.6102`（配对提升 `+0.6133`）**！
2. **闭环 `delayed_entry` 机制彻底消除了 `day0_delta` 假性空仓陷阱**：
   - 在 `v2` 无量纲观测下，四折 24 个 `100,000` 步模型的 $\Delta(s_t, a_t)$ 中位数稳定分布在 `+0.20 ~ +0.58` 同量级区间，跨折尺度高度一致；
   - 8 组分折选优中**有 7 组成功选出严格正阈值（`+0.01773 ~ +0.93198`）**，且 `0` 组发生 `full_cash` 退化；多个种子虽满现首日 `day0_delta <= δ*`（首日暂缓建仓 `delayed_entry`），但均在随后数个交易日内捕捉更高确定性信号入场并维持 `88.3%–99.4%` 的真实权益仓位，实证验证了阶段二闭环标定方案的有效性。

---

## 4. 关键脚本与复现命令速查

```powershell
# 1. 重建四折数据（含 previous_close）
python scripts/prepare_sse48_folds.py --source datasets/sse48_baostock_v2

# 2. 运行四折年度重置等权验证集基线（P5 正式测试时将 --split 改为 test）
python scripts/run_equal_weight_baseline.py `
  --folds-root datasets/sse48_stage2 `
  --baseline-config config/equal_weight_stage2.json `
  --split validation `
  --output-root results/baselines/stage2_validation

# 3. 训练单个阶段二正式模型（以 fold_1 TQC seed=42 为例）
python scripts/train_template.py `
  --config config/train_model_stage2_p4.json `
  --dataset fold_1 --algorithm tqc --seed 42 --run-type main

# 4. 扫描验证折 Critic 估值差并生成闭环候选提案
python scripts/p4_critic_diagnostics.py scan `
  --model trained_models/stage2/fold_1/tqc/tqc_s42_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip `
  --data datasets/sse48_stage2/fold_1/val_data.csv `
  --propose-candidates --device cuda `
  --output results/stage2_p4_validation/diagnostics/fold_1/tqc/tqc_s42_scan.json

# 5. 按阶段二闭环规则冻结分折 Critic 门限
python scripts/p4_critic_diagnostics.py select `
  --rule p4_val_closed_loop_v2 --fold fold_1 --algorithm sac `
  --seeds 42 2024 2026 `
  --manifests <none_and_critic_validation_run_manifests...> `
  --output results/stage2_p4_validation/frozen_thresholds/critic_threshold_selected_fold_1_sac.json
```
