# 阶段二 P1 训练环境交接说明 v1

**交接方**：P1<br>
**接收方**：P2/P3/P4<br>
**开发基线**：阶段二基线 `main@1a05467`<br>
**状态**：P1 T21/T23 已完成；等待 P2 T22/T24 提供四折 `previous_close` 数据并完成回测适配后进入 G1 联调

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

## 5. G1 待完成

P1 自测完成后，G1 由 P1/P2 联调完成：

- [ ] P2 交付四折数据与 `previous_close`；
- [ ] v2 回测 runner 对账通过；
- [ ] PPO/RecurrentPPO 短训、重载和验证回放通过；
- [ ] LSTM 隐藏状态跨步传递及回合重置测试通过；
- [ ] 更新环境交接记录后移交 P3/P4/P5。
