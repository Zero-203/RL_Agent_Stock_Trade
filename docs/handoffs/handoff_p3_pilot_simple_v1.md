# P3 第二步交接 · GPU 试跑与简单门限

2026-11-28 按 P3 负责人指示启动第二步。分支起点为 main 的 `65d1def9`。公共训练、回测、P4 Critic 与同池等权代码来自 `164f774f`，已与 P4 归档提交 `5aa6ae5e` 的对应源码比对。共同实验约定的 P4 回复仍待登记。

## 5080 试跑与配置

P3 用真实 SSE48 训练数据、种子 42、CUDA 12.8、无门限运行了两个算法，每个算法分别完成 128 步 smoke、2,048 步 pilot 和 4,096 步资源复测。每份模型均经训练入口保存、重载和验证。下表为 4,096 步的完整命令墙钟时间，内存及整机 GPU 显存每两秒采样一次，含启动和验证开销。初次采样遗漏 Windows 子进程，下表采用进程树复测值。

| 算法 | 实际交互步 | 墙钟时间 | 进程树 RSS 峰值 | 整机显存采样峰值 |
| --- | ---: | ---: | ---: | ---: |
| PPO | 4,096 | 24.72 秒 | 1,869 MiB | 2,644 MiB |
| RecurrentPPO | 4,096 | 28.83 秒 | 1,976 MiB | 2,671 MiB |

P3 侧沿用试跑前登记的[训练配置](../../config/train_model_p3_ppo.json)，版本 `2d62d43`。两个算法使用相同的 `n_steps=512`、`batch_size=64`、10 个优化轮次、学习率 0.00025、熵系数 0.01 和两个 64 单元的策略及价值隐藏层。循环策略额外使用单层 64 单元 LSTM。正式预算拟按每模型请求 100,000 步执行，单环境整段采样时预期实际为 100,352 步，最终以各运行清单为准。正式种子为 42、2024、2026。参数依据试跑可执行性确定，本阶段未按收益筛配置。

4,096 步试跑可用如下命令复现。项目会拒绝覆盖同名模型；本机已有产物时可直接复核原清单。

```powershell
$python = '.\temp\p3-5080\venv\Scripts\python.exe'
& $python scripts/train_template.py --config config/train_model_p3_ppo.json --dataset sse48_baostock_v2 --algorithm ppo --seed 42 --run-type pilot --timesteps 4096 --device cuda
& $python scripts/train_template.py --config config/train_model_p3_ppo.json --dataset sse48_baostock_v2 --algorithm recurrentppo --seed 42 --run-type pilot --timesteps 4096 --device cuda
```

## 真实模型回放与状态检查

在独立验证回放中，每个 4,096 步模型均覆盖 485 个交易日。两条路径的 484 个决策日 × 48 只股票共 23,232 个成交数量逐项相同。两模型的逐日账户价值最大绝对差均为 4.66 × 10⁻¹⁰。针对真实 RecurrentPPO，额外在训练和验证数据的四日片段上核验两条预测路径：新回合从空状态开始，连续交易日接收到上一步的真实隐藏状态，显式重置可消除上一段状态的影响。

| 算法 | 训练运行 ID | 模型 SHA256 |
| --- | --- | --- |
| PPO | `ppo_s42_76ddd6d900__run-20261128T095723Z-bfb746` | `db15a76d8b660daacbfc9b01d523fc378fae3d03a6eff4d7dc598961f7686dd4` |
| RecurrentPPO | `recurrentppo_s42_887a696433__run-20261128T095748Z-18ab41` | `48be1186668c5428474afeb000e760ad76267b27a7d0964ee1842fe612f48228` |

将上表运行 ID 对应的 `results/train_model/sse48_baostock_v2/<运行ID>/run_manifest.json` 作为唯一参数传给 `scripts/validate_p3_replay.py` 即可复核。脚本输出位于 `results/p3_validation/<回放ID>/p3_checks.json`。

## P4 简单门限接入

独立提交 `8a3b311` 包含实现、测试和[可直接传给回测命令的示例 JSON](../../config/simple_threshold.example.json)。用与环境相同的 float32 乘法和向零取整得到请求量，逐资产保留 `abs(q) >= q_min` 的原始动作，返回逐资产布尔接受标记。停牌及风险强平仍由共享环境处理。审计指纹自动覆盖新增源码。相同提交在工作副本中的换行形式会影响现行的按字节哈希，配对时应在同一工作副本运行并保留各自清单。

在 P4 归档的 SAC 和 TQC 种子 42 正式模型上，各完成一次验证集接口验收，示例采用 `q_min=5`。两个模型的 SHA256 均与 P4 交接单一致，回放覆盖全部 485 日，账户对账通过。最终验收记录的条件 ID 为 `simple-737dd894f9c8`。该示例仅用于接入验收，最终门限仍须按共同确认后的验证规则选出。

```powershell
& $python scripts/backtest.py run --model <P4模型.zip> --data datasets/sse48_baostock_v2/val_data.csv --split validation --threshold-mode simple --threshold-config config/simple_threshold.example.json
```

回归覆盖 63 个离线项目用例，包括正负临界值、低于门限、非法配置、`q_min=1` 的订单与账户等价性、门限拒单后的停牌与风险强平，以及 P4 的 Critic 和等权基线。上游依赖 Yahoo 在线下载的 `test_core.py` 不计入此数。下一阶段依赖 P3/P4 共同登记的协议；正式测试还依赖最终门限和 P5 选中模型冻结。
