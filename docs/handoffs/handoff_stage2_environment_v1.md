# 阶段二 G1 环境联调与交接说明 v1

**交接方**：P1/P2<br>
**接收方**：P3/P4/P5<br>
**开发基线**：阶段二基线 `main@1a05467`；合入 P1 `7cc4ba9` 与 P2 `baf87f3` / `84c8a88`<br>
**状态**：P1 T21/T23 与 P2 T22/T24 已完成；G1 已通过，正式移交 P3/P4 启动第 2 周任务（T26–T30），并同步 P5 核对下游入口

## 1. 交付内容

### 1.1 新增文件

- `src/trading_environment_stage2.py`：阶段二 `ScaleInvariantTradingEnv`；
- `config/train_model_stage2_p1.example.json`：P1 阶段二共享环境与 PPO/RPPO 接口示例；
- `unit_tests/test_stage2_environment.py`：v2 语义、兼容性和随机回合测试；
- `docs/modules/module_stage2_train_model.md`：阶段二训练环境接入说明。

### 1.2 修改文件

- `src/trading_environment.py`
  - `build_environment(..., training=False)` 增加训练/验证分流；
  - `env_version="v1"` 保持原 `AdjustedTradingEnv`；
  - `env_version="v2_scale_invariant"` 构建阶段二环境；
  - 环境源码哈希增加 `trading_environment_stage2.py`。
- `src/train_model/config.py`
  - 校验 `env_version`、金额动作比例、集中度系数和随机回合长度。
- `src/train_model/runner.py`
  - 训练环境以 `training=True` 构建，验证环境以 `training=False` 构建；
  - 元数据记录 `environment_version`、动作执行、观察映射和奖励映射。

## 2. 已实现契约

### 2.1 v2 观察

返回观察维度保持 `1 + 48 + 48 + 8×48 = 481`。返回值使用 numpy 浮点数组，内部 `state` 仍保留账本原始量。v2 要求四折数据包含正有限 `previous_close`，首日也使用同股票上一真实交易日收盘价。

### 2.2 v2 动作

```text
requested_i = trunc(action_i * action_notional_ratio * V_t / price_i)
```

P1 默认 `action_notional_ratio=0.05`，先卖后买；资金不足时买单按请求金额降序、同金额按资产索引升序。停牌、持仓和风险强平优先级沿用共享账本逻辑。输入动作仍为 `Box[-1, 1]^48`。

### 2.3 v2 奖励与回合

```text
reward = 100 * (pnl_return - concentration_lambda * concentration_penalty)
```

`info` 返回 `pnl_return`、`concentration_penalty`、`equity_weight`、请求股数和成交股数。训练回合可配置 504 个交易日随机起点；回合在 503 次有效转移后截断并由 SB3 重置。验证与回测不随机起点、不给 `episode_length` 截断，从第 0 日连续执行至数据末端。

## 3. P2 接收事项

1. `scripts/prepare_sse48_folds.py` 为四折行情每行生成 `previous_close`；首个训练日期须从 `features_with_warmup.csv` 回查前一日，不跨 ticker、停牌状态或缺失行借用。
2. `src/backtest/runner.py` 对 v2 不得继续以 `action * hmax` 推算请求股数；直接调用 `env.action_to_shares(action)` 消费统一映射。
3. 回测奖励对账改为读取 `info["pnl_return"]`，使用真实账本变化验证净值；集中度惩罚不进入账户净值。
4. P2 增加 `metrics.json` 的 `effective_n`、`top1_weight_mean`、`top5_weight_mean`、`mean_exposure`。
5. `unit_tests/test_backtest.py` 在 P2 完成后补 v2 回测对账；P1 现有测试只验证环境本体与动作/奖励语义。

## 4. 自测结果

已通过：

```text
unit_tests/test_stage2_environment.py    8 passed
unit_tests/test_backtest.py              14 passed
python -m compileall                    passed
```

覆盖项：

- v1 默认仍返回原始状态并使用 `hmax`；
- v2 观察为有限无量纲数组且维度为 `1 + 2N + 8N`；
- 低价股与高价股相同动作对应相同请求金额；
- 相对收益与集中度惩罚公式可对账；
- 随机训练起点对固定种子复现；
- 504 日配置的训练环境按真实转移截断，验证环境不截断；
- v2 缺失 `previous_close` 或未知指标转换时显式失败。

## 5. G1 验收结论

G1 已于 2026-12-11 完成，**通过，可启动 T26/T27**。

- [x] 从冻结 `datasets/sse48_baostock_v2/` 重建四折数据，训练／验证／测试分别为 `1198/232/242`、`1205/232/242`、`1204/232/243`、`1202/233/200` 日；两次重建的 29 个清单及 CSV 文件逐字节一致。
- [x] 四折行情均含正有限 `previous_close`；折测试日共 927 个，顺序与阶段一原测试日一致，两个尾部隔离带各为 10 个交易日。
- [x] T22/T24 对应的离线验收集 58 项测试全部通过；P2 v2 金额换算、`pnl_return`、账本、手续费、集中度和四项组合指标均通过。
- [x] Fold 1 的 PPO、RecurrentPPO 各实际训练 16 步，完成保存、重载及 232 个验证日连续回放。
- [x] PPO、RecurrentPPO 的训练端与 P2 回测端逐日账户价值最大绝对差均为 `0.0`；`231 × 48` 个实际成交单元逐股、逐日无差异。
- [x] RecurrentPPO 跨步隐藏状态及新验证回合重置路径通过；真实 232 日回放中状态连续性与两端一致性均通过。
- [x] 组合指标 `effective_n`、`top1_weight_mean`、`top5_weight_mean`、`mean_exposure` 已正常写入回测产物。
- [x] 已更新环境交接记录，可向 P3/P4/P5 移交训练、数据、验证和回测入口。

G1 本机复核产物位于 `results/g1_stage2/`：`m/` 为模型，`p1/` 为训练端验证，`p2/` 为独立回测。P2 原交接记录的总清单 SHA256 为 `452f252e4c94f3c6d51aac71a3f37a81931fd361c0f5578e1dfeccd97919480d`；本机从当前冻结源数据重建为 `9d1c79767a4c613b39dbfb348801ad52b7e5cdc2059fd240b916426d58c9bd86`。二次重建结果稳定，G1 不受该跨机清单值差异阻塞；跨机复现时应随结果携带当次根清单、输入清单和 24 个 CSV 指纹。

## 6. P3 / P4 接收清单、执行顺序与调参注意事项

### 6.1 本地数据准备

四折数据不入 Git，请在项目根目录基于阶段一冻结源数据重建：

```powershell
python scripts/prepare_sse48_folds.py --source datasets/sse48_baostock_v2
```

生成目录为 `datasets/sse48_stage2/fold_1` 至 `fold_4`（含 `previous_close` 与 `folds_manifest.json`）。训练配置统一设 `"data.root_dir": "datasets/sse48_stage2"`，通过 `--dataset fold_1` 等指定折次。

### 6.2 参考文档

- 执行分工与门禁：[阶段二开发、验证与测试执行计划](../阶段二开发、验证与测试执行计划.md)（重点看第 2、3 节与 G2 门禁）
- 四项改进口径：[阶段性结果分析与重训调整计划 v2](../阶段性结果分析与重训调整计划_v2.md)（§3.2–§3.5）
- P2 数据与回测自测：[阶段二 P2 数据与回测交接说明 v1](handoff_stage2_p2_backtest_v1.md)
- 阶段二模块接口：
  - 训练环境：[阶段二训练环境说明](../modules/module_stage2_train_model.md)（示例配置：`config/train_model_stage2_p1.example.json`）
  - 四折数据：[阶段二 SSE48 四折数据](../modules/module_stage2_data_sse48.md)（切分配置：`config/sse48_stage2_folds.json`）
  - 回测对账与组合指标：[阶段二回测接入说明](../modules/module_stage2_backtest.md)

### 6.3 工作内容与分工

- **P3（T26 / T28 / T29 / T30）**
  1. 新增 `config/train_model_stage2_p3.json`；
  2. 在 `src/thresholds/simple.py`、`src/backtest/runner.py`、`scripts/select_p3_simple.py` 实现阶段二比例简单门限 `notional_ratio_v1`（保留旧 v1 `q_min` 行为不回归；同时要求 `|a_i| >= a_min` 且 `|env.action_to_shares(a)[i]| >= 1`，过滤率与自然取整归零、停牌未成交分开统计）；
  3. 负责 PPO、RecurrentPPO 的 Fold 1/2 Pilot、4 折 × 2 算法 × 3 种子（24 次）正式重训与无门限验证，以及跨 SAC/TQC 的逐折简单门限冻结。
- **P4（T27 / T28 / T29 / T30）**
  1. 新增 `config/train_model_stage2_p4.json`；
  2. 更新 `scripts/p4_critic_diagnostics.py` 与 `src/thresholds/selection.py`（保留 `src/thresholds/critic.py` 同状态比较语义；增加满现首日 `day0_delta`、轨迹分位数、闭环入场与拒绝率诊断，剔除预先可判定的全程拒单与近似空仓候选，不仅按 Sharpe 选优）；
  3. 负责 SAC、TQC 的 Fold 1/2 Pilot、4 折 × 2 算法 × 3 种子（24 次）正式重训与无门限验证，以及逐折 Critic 门限冻结。
- **P3 / P4 共同负责（G2 交接）**
  - 完成同池等权年度重置基线适配与验证折自验（复用 `src/baselines/equal_weight.py`、`scripts/run_equal_weight_baseline.py`）；
  - 根据 Pilot 冻结正式超参、门限候选与基线配置；
  - 完成后共同提交 `docs/handoffs/handoff_stage2_training_validation_v1.md` 移交 P5。

### 6.4 约定执行顺序与 G2 启动门禁

1. **代码适配（T26 & T27 并行）**：P3 落地 `notional_ratio_v1` 并补单测；P4 落地阶段二 Critic 诊断与闭环选优；确认各自示例配置可跑通短流程。
2. **开发折 Pilot（T28）**：在 Fold 1/2、`seed=42`、缩短预算（建议 `20k–30k` 步）下开展四算法环境与超参消融，并用 SAC/TQC pilot 模型交叉验证简单门限拒绝率。
3. **通过 G2 启动门禁并冻结配置（G2A）**：全部满足以下四项后再启动 48 次正式训练（未通过时保留诊断并缩减到修复后的最小对照，不直接进入全量训练）：
   - ① 日均 `top1_weight_mean < 20%` 且 `effective_n >= 10`；
   - ② 低价股（`<¥5`）与高价股（`>¥100`，主要是 `600519.SS`）均能形成 `2%–5%` 仓位；
   - ③ 至少两个非零门限候选在可判定种子上非空，拒绝率处于 `5%–85%`（不以近似空仓候选作为有效结论）；
   - ④ 账户对账、RecurrentPPO 跨步状态与回合重置检查通过。
4. **正式重训与无门限验证（T29）**：按冻结配置各自完成 24 次训练（4 折 × 2 算法 × 3 种子 `42 / 2024 / 2026`，计划请求 `100,000` 步）及验证回放。
5. **逐折门限冻结与交接（T30 → G2B）**：严禁使用测试集调参或选门限；按 `final_deliverables/P{n}_stage2/` 规范归档并向 P5 交付新模型、验证清单、门限台账和等权基线配置。

### 6.5 调参关键注意事项（结合 G1 实测）

1. **`reward_scaling` 在 v2 环境中不生效**：`ScaleInvariantTradingEnv.step` 已固定按 `100 × (pnl_return - concentration_lambda × concentration_penalty)` 计算奖励，配置中的 `reward_scaling: 1.0` 仅用于校验，调整该字段不会改变奖励尺度。
2. **警惕高价股取整死区（门限 ②、③ 共源风险）**：
   - 在 `action_notional_ratio = 0.05`、本金 `100 万` 下，`600519.SS`（验证期复权价约 `¥1487–¥2253`）买入 1 个模拟单位需要 `|a| >= 0.030–0.045`，而低价股仅需约 `0.0001`。
   - G1 16 步模型因去量纲输入叠加小初始化，`max |a|` 仅约 `0.012`，导致 `600519.SS` 231 个验证日全部落入 `hold_or_integer_rounding` 死区。
   - Pilot 若出现高价股 0 仓位，先检查 `actions.csv` 的 `|model_action|` 分位数，排查训练步数不足或熵项压制动作均值，不急于大幅调大 `action_notional_ratio`。
3. **`concentration_lambda` 避免“靠降仓伪装分散”**：
   - 惩罚项满足 $W_{\text{eq}}^2(\text{HHI}_{\text{eq}} - 1/48)$，压低总仓位会以平方速度减小惩罚。
   - 先运行 `concentration_lambda = 0` 对照，再评估 `0.001 / 0.0015 / 0.002`，同步检查 `mean_exposure`、`effective_n`、`top1_weight_mean`，确认分散改善并非来自空仓规避惩罚。
4. **P3 专项（PPO / RecurrentPPO & 简单门限）**：
   - 对照 `ent_coef ∈ {0.01, 0.001}` 时，重点检查 48 维动作下 `0.01` 是否将均值压在取整死区附近，或 `0.001` 是否过早塌缩；
   - RecurrentPPO 保持 `n_steps = 512`（与训练回合 `episode_length = 504` 的 503 次转移匹配），避免过短削弱长程记忆；
   - 简单门限 `a_min ∈ {0.05, 0.10, 0.20}` 尽早在 P4 的 SAC/TQC pilot 模型上核验拒绝率；若 SAC/TQC 动作普遍饱和导致三档均 `< 5%`，在 G2 冻结前联合登记扩充候选。
5. **P4 专项（SAC / TQC & Critic 门限）**：
   - 对照自动熵（如 `auto_0.1`）与固定 `ent_coef = 0.005` 时，除验证 Sharpe 外同步检查 `|model_action|` 分位数、高/低价股仓位与简单门限拒绝率，防范“均值趋零卡死”或“全面 `±1` 饱和”；
   - TQC 对照 `top_quantiles_to_drop_per_net ∈ {2, 4}` 时，`truncated_quantile_mean` 会直接读取该参数，两组 `drop` 须各自执行 `p4_critic_diagnostics.py scan` 单独标定阈值；
   - v2 奖励尺度已变为无量纲相对收益，阶段一 Critic 阈值作废；`δ = 0` 在 `Δ > δ` 严格不等号下仍会拒单，不等于无门限；最终候选须经逐种子闭环验证。

> **完成状态**：G1 已完成并签收。P3 可启动 T26，P4 可启动 T27；G2 仍须按计划完成 pilot 门禁、参数冻结、重训和基线交接。
