# P3 与 P4 实验约定 · v1 待确认稿

准备日期为 2026-11-28。P3 按负责人要求向 P4 已完成的六次正式训练对齐。本稿供双方审阅；P4 此前运行的日期以其交接单为准。共同确认日期、双方回复及修改项待补录。

## 开发起点与交接依据

| 项目 | 版本或结论 |
| --- | --- |
| P3 起点 | 从 `origin/main` 的 `65d1def987bbd4c0564c3fd475d08a75395a7516` 创建本地 `P3`。 |
| P4 归档 | [P4 交接单](https://github.com/Zero-203/RL_Agent_Stock_Trade/blob/5aa6ae5e/docs/handoffs/handoff_p4_sac_tqc_validation_v1.md)，提交 `5aa6ae5e4f920603b2b72f588aec6b8a6e2e503a`。 |
| 公共接口 | `main` 的统一入口登记 PPO、DDPG、TD3、SAC。公共开发提交 `31c956571e3cf9c2b20b37e70a3c284e5fc853b3` 有 RecurrentPPO、LSTM 回放和门限接口，P4 在其上接入 Critic。共同约定确认后对齐公共接口，保留 P4 的 Critic 分支、现有测试和共享环境。 |
| 必读材料 | [S0 基础联调交接单](../handoffs/handoff_s0_baseline_integration_v1.md) 第 3、4.1 节及[小组项目计划](../小组项目计划.md) 第 2、4、7 节。 |

## P3 拟沿用的共同控制量

- 数据集为 `sse48_baostock_v2`。训练期 2017-01-16 至 2020-12-31，验证期 2021-01-04 至 2022-12-30。沿用 P2 的 48 股顺序、8 项指标及 481 维观测、48 维动作。
- 配置沿用 P4 的完整 `environment` 段。初始资金 1,000,000，买卖费率各 0.001，`hmax=100`，`reward_scaling=0.0001`，`price_basis=adjusted_virtual_units`，`tradability_policy=enforce_column`，风险列为 `turbulence`，强平阈值为 `null`。
- 每种算法按种子 `42、2024、2026` 各运行一次。P4 每模型实际使用 100,000 环境步，P3 拟采用相同的请求步数。P3 在正式训练前用 pilot 核对耗时、内存与可行性，登记 PPO/RecurrentPPO 的 rollout 长度、实际步数及各自超参数。预算如需调整，先双方重议并记录。
- 训练、验证和测试分别使用公共入口及同一共享环境。同池等权买入持有沿用 P4 归档的实现及验证曲线，由 P2 核对口径。测试集留给门限及 P5 选中模型全部冻结后的正式回测。

## 简单门限与验证选择提案

P3 编写简单门限，P4 在其原有 6 个 SAC/TQC 模型上运行 S1/T1；P3 的 PPO、RecurrentPPO 记忆对照均以无门限条件运行。

1. 按共享环境的数值类型与取整路径逐资产计算 `q_i = trunc(a_i × hmax)`。候选建议 `q_min ∈ {2, 5, 10}`。当 `abs(q_i) < q_min` 时置零，恰好等于门限时保留原始连续动作。`q_min=1` 用于等价性检查。最终仍由环境处理停牌、资金、持仓及强平。
2. 提议 SAC/TQC 共用一个 `q_min`。仅在验证集对每个候选分别计算两个算法、各三个种子的 `metrics.json → strategy.sharpe`，取六个值的等权均值。每个模型和种子只计一次，保留每个条件的原始指标及模型、数据、门限实现哈希。
3. 任一所需运行缺失、失败或 Sharpe 为 `null`、非有限值，候选无效。若所有候选均无效，记录未能选出。与最高有效均值之差不超过 `1e-9` 视作并列，取较小的 `q_min`。容差边界按 [P4 实际选优代码](https://github.com/Zero-203/RL_Agent_Stock_Trade/blob/5aa6ae5e/src/thresholds/selection.py) 的 `<=`。六模型汇总是 P3 提案，待双方确认。P4 已登记的 Critic 选择按各算法分别进行。
4. 两人先确认候选和选择规则，再开发、试跑和正式验证；选出的具体门限由验证结果决定。P5 收齐十二个候选并冻结选中模型后，按计划做测试回测。

## P3 本机准备核验（2026-11-28）

- 数据来自 P4 归档的训练、验证行情及对应指数。四份 CSV 的 SHA256 均匹配 P2 的 `config/sse48_baostock_v2_universe.json`，按日证券顺序与冻结的 48 股名单一致。训练期 965 日、46,320 条；验证期 485 日、23,280 条。公共入口 `scripts/backtest.py check-data` 两次均返回 `input_compatible=true`，缺失列及非有限数值行均为零。
- 本机使用仓库下的 `.venv`，Python 3.9.13。以 P4 提交 `5aa6ae5e` 的 `requirements-lock.txt` 安装并逐项核验 179 个固定版本，包含 SB3 / sb3-contrib 2.7.1 和 PyTorch 2.8.0+cu126。补齐安装工具 setuptools 80.9.0 满足 ccxt 要求；FinRL 0.3.8 可编辑安装，ElegantRL 0.3.10 来源提交 `24228304867bdc80165de435a598ef90b1893598`。`python -m pip check` 通过。
- P3 工作副本的共享环境与 FinRL 基类文件 SHA256 分别为 `1533394fc3ea7c295765df25b3782f676766537f6ec87922d681a19de6525ce9`、`78d0151edd4637299250e196b966d22715f2ebbfc335985606718d53c4b58d64`，均与 P4 记录一致。
- CPU 的 LSTM 前向及反向运算通过。本机 RTX 5080 Laptop 的计算能力为 sm_120，锁定的 CUDA 12.6 包最高支持 sm_90。CUDA 可见，实际运算报 `no kernel image is available`。建议在共同确认后先显式使用 CPU 做 pilot，以耗时决定继续使用 CPU 或在兼容 GPU 上使用同一套依赖，并在运行清单记录实际设备。
- 可在本机 `temp/p3-preflight/` 查看 `environment_checks.json`、`data_checks.json`、`train_check.json`、`val_check.json`。本次准备仅执行依赖、数据及基础运算核验；模型 smoke、pilot、正式训练和测试集回测均留在后续阶段。

## 确认记录

| 项目 | 当前记录 |
| --- | --- |
| P3 准备依据 | 2026-11-28，P3 负责人要求向 P4 实际配置对齐。 |
| P4 对本稿的回复 | 待填实际回复、日期及修订项。重点确认简单门限候选、六模型汇总、无效及并列规则。 |
| 共同冻结版本 | 双方同意后登记实际日期、协议版本及对应提交，再启动 P3 开发。 |
