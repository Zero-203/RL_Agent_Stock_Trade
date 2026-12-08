# 阶段二训练环境与模型接入说明

## 适用范围

P1 交付的阶段二训练环境版本为 `env_version="v2_scale_invariant"`。v1 默认行为、原动作坐标、原观察状态和阶段一模型回放入口保持不变。P2 在回测侧消费相同环境配置；P3/P4 在算法配置完成后复用训练入口。

## 入口与配置

- 配置示例：`config/train_model_stage2_p1.example.json`
- 训练入口：`scripts/train_template.py`
- 共享构建器：`src/trading_environment.build_environment(frame, environment_config, training=...)`
- v2 实现：`src/trading_environment_stage2.py`

阶段二新增环境字段：

| 字段 | 含义 | 约定 |
| --- | --- | --- |
| `env_version` | 环境版本 | `v1` 或 `v2_scale_invariant` |
| `action_notional_ratio` | 单资产单步请求金额上限占成交前净值比例 | 阶段二起点 `0.05` |
| `concentration_lambda` | 权益内集中度正则系数 | 阶段二候选区间 `[0.001, 0.002]`，起点 `0.0015` |
| `observation_clipping` | 单日收益归一化裁剪 | 默认 `0.25` |
| `random_episode_start` | 是否训练时随机选择回合起点 | 仅训练环境生效 |
| `episode_length` | 随机训练回合覆盖的交易日数 | 阶段二为 `504` |

训练调用 `training=True`，验证及回测调用 `training=False`。因此相同配置下，训练可使用随机起点和有限回合长度，验证与测试始终从首日连续回放且不被截断。

## 账本与观察分离

环境内部 `state` 仍保存原始现金、复权模拟价格、模拟持仓单位和技术指标。只有返回给策略网络与 Critic 的观察执行 481 维无量纲映射：

- 现金权重 `cash / V`；
- 日收益 `clip(p_t / p_(t-1) - 1, -observation_clipping, observation_clipping)`；
- 持仓市值权重；
- MACD 除以价格；
- 布林上下轨及 30/60 日均线改为相对价格偏离；
- RSI、CCI、DX 按固定尺度转换。

v2 每行必须提供正有限的 `previous_close`，由 P2 的四折数据准备脚本从同股票上一真实交易日补充；环境遇到缺失或不有限值显式报错。

## 动作与奖励

动作仍为 `Box[-1, 1]^48`，不改变四算法网络头：

```text
requested_shares_i = trunc(a_i * action_notional_ratio * V_t / price_i)
```

P2/P3 使用 `env.action_to_shares(action)` 获取统一请求股数，不在下游重写 `action * hmax` 或复现净值比例映射。执行顺序为先卖后买。买单在资金不足时按请求金额降序排序；同金额按股票槽位索引排序。停牌、现金、持仓及风险强平规则沿用共享环境。零动作表示不发起自愿订单，强制风险规则仍优先。

训练奖励为：

```text
100 * [pnl_return - concentration_lambda * concentration_penalty]
```

其中 `pnl_return=(V_(t+1)-V_t)/V_t`，集中度为权益内超额 HHI。每步 `info` 同时返回 `pnl_return`、`concentration_penalty`、`equity_weight`、`requested_shares` 和 `executed_shares`。

## P2 使用约定

- 四折 CSV 必须增加 `previous_close` 列。
- 回测不能继续使用 `action * hmax` 推算请求股数；应消费环境的请求映射或调用统一辅助方法。
- 回测净值只按账本扣费价值对账；相对奖励与集中度惩罚是训练诊断，不直接计入账户净值。
- v2 输出动作空间维度仍为 48，观察维度仍为 481，门限接口的原始动作坐标保持 `[-1, 1]`。

## 兼容与留档

v1 配置未设置 `env_version` 时默认构建原 `AdjustedTradingEnv`。训练元数据增加 `environment_version`、`action_execution`、`observation_mapping` 和 `reward_mapping`，用于 P2 回测分流。环境哈希同时包含 `src/trading_environment.py`、`src/trading_environment_stage2.py` 和上游 FinRL 环境源码。
