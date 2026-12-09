# 阶段二 P2 数据与回测交接说明 v1

P2 的 T22/T24 实现提交为 `baf87f3d21ef0dfb63d7c05db854643e493f4602`，位于 `codex/stage2-folds`，基于 P1 的 `P1_all@7cc4ba93042bfc3a26cda6aa5cec100b52b0803e`。以下结果为 2026-12-09 的 P2 自测，供 P1 执行 G1 时复核。

## 产物

| 产物 | 路径 |
| --- | --- |
| 四折生成入口和配置 | `scripts/prepare_sse48_folds.py`、`config/sse48_stage2_folds.json` |
| 四折股票、指数和各折清单 | `datasets/sse48_stage2/fold_1/` 至 `fold_4/` |
| 四折总清单 | `datasets/sse48_stage2/folds_manifest.json` |
| Fold 1 无门限短训练配置 | `results/p2_s2/1209095541/smoke_config.json` |
| PPO、RecurrentPPO 模型、训练端验证产物和回测 | `results/p2_s2/1209095541/m/`、`p1/`、`p2/` |
| 自测报告 | `results/p2_s2/1209095541/selftest_report.json` |

数据和运行结果由各成员本地保管。根据[数据说明](../modules/module_stage2_data_sse48.md)从阶段一冻结源文件重建。该次生成的总清单 SHA256 为 `452f252e4c94f3c6d51aac71a3f37a81931fd361c0f5578e1dfeccd97919480d`。四折行情和 P1 的 `previous_close` 字段已对齐。

## 自测结果

| 检查 | 结果 |
| --- | --- |
| 四折数据 | 24 个 CSV 指纹匹配。逐行核对了共 319,920 行股票切片及其 `previous_close` 来源。8 个训练/验证尾部隔离带各为 10 个交易日。四折测试日数 242 / 242 / 243 / 200，按顺序与阶段一原 927 日一致。 |
| 自动测试 | 58 项通过。包括回测和门限 33 项、v2 环境 8 项、训练接口 8 项、缓存 2 项、Critic 门限 7 项。 |
| Fold 1 PPO / RecurrentPPO | CPU 各短训 16 步，分别重载并回放完整 232 个验证日。两算法的 P1/P2 逐日资产最大绝对差均为 0，逐股成交单位一致。 |
| 回测对账 | 验证 v2 金额换算、`pnl_return`、实际成交、手续费和净值。组合指标覆盖正常持仓及全现金账户。 |

## G1 回放入口

P1 训练配置的 `data.root_dir` 设为 `datasets/sse48_stage2`，训练选择 `--dataset fold_1`。验证回放使用该模型对应的 `val_data.csv`。例如在本机重放已产出的 RecurrentPPO 模型：

```powershell
python scripts/backtest.py run `
  --model results/p2_s2/1209095541/m/fold_1/recurrentppo/recurrentppo_s42_t16_lr0p00025_n8_b8_ent0p01.zip `
  --data datasets/sse48_stage2/fold_1/val_data.csv `
  --benchmark datasets/sse48_stage2/fold_1/val_index.csv --split validation --threshold-mode none
```

回测字段与指标见[阶段二回测说明](../modules/module_stage2_backtest.md)。当前 G1 用无门限回放。阶段二简单门限由 P3 接入，正式 Critic 门限参数由 P4 后续选定。
