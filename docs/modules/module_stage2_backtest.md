# 阶段二回测接入说明

回测沿用 `scripts/backtest.py run`。`run_backtest` 从模型元数据读取本次训练使用的数据集、资产顺序和环境配置。`env_version=v2_scale_invariant` 选择阶段二环境，准备数据时校验每条 `previous_close` 均为正有限数。验证仍核对模型记录的验证 CSV 指纹，并从选定折的第一个交易日以满现金回放。旧模型按其训练时的环境源码版本回放。

示例见 [P2 阶段二交接说明](../handoffs/handoff_stage2_p2_backtest_v1.md)。折目录和清单见 [阶段二 SSE48 四折数据](module_stage2_data_sse48.md)。

## 请求、成交和净值对账

- 阶段二先应用门限并复验动作，再用 `env.action_to_shares(action)` 取得请求股数。回测在真实账本上对比环境 `info` 的请求、成交及持仓变化，并检查现金变动、手续费和停牌状态。`actions.csv` 继续记录模型动作、门限动作、环境请求和实际成交。风险强平以环境判定为准。
- `account_value.csv` 以估值日对齐 `pnl_return`、`concentration_penalty` 和 `training_reward`。`pnl_return` 与账本的 `V[t+1]/V[t]-1` 对账，后两列用于检查策略训练信号。收益率、净值和回撤由扣费后账户价值计算。首行是初始账户，三列诊断为空。
- v1 保留原来的股数换算、奖励对账和 `q_min` 简单门限。v2 的简单门限由 P3 接入 `notional_ratio_v1`，当前选择 `simple` 会明确报未实现。无门限和 Critic 调用仍使用原动作坐标。

## 组合指标

`metrics.json` 的 `strategy` 下新增四项。均值按回放估值日计算，包含满现金起步日。

| 字段 | 定义 |
| --- | --- |
| `effective_n` | 先按每日股票市值占股票总市值的比例计算权重，再求 `1/Σ权重²`。对有股票仓位的估值日取均值。全程空仓为 `null`。 |
| `top1_weight_mean` | 每日最大一只股票市值占账户总价值的比例，再按日取均值。 |
| `top5_weight_mean` | 每日前五只股票的市值合计占账户总价值的比例，再按日取均值。 |
| `mean_exposure` | 每日股票总市值占账户总价值的比例，再按日取均值。 |

后三项的空仓日为 0。结合有效持股数和总仓位判断配置是否更分散。
