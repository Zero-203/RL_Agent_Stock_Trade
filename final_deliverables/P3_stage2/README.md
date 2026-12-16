# P3 阶段二交付包

- 负责成员：P3（常规组：`PPO`、`RecurrentPPO` 四折滚动正式训练、比例简单门限 `notional_ratio_v1` 分折选优冻结；`T29 / T30` 由 P4 按 [handoff_stage2_p3_pilot_v1.md](../../docs/handoffs/handoff_stage2_p3_pilot_v1.md) 授权在本机统一代跑并配对核验）
- 阶段：阶段二（`T26–T30` & `G2` 正式重训与分折门限冻结交接）
- 权威归档：`P3_stage2.zip`（大小：`56.81 MB`，SHA256：`386a39c2619f1b8b00948f0a3b45f8fd74ad277164a40f8a0d320b2f7538b2c1`）
- 使用状态：**阶段二现行正式交付**（供 P5 执行 `T31` 四折 12 模型无门限选优、`G3` 双冻结与 `T32` 正式测试回放，供 P6 执行 `T34` 统一报告汇总；阶段一历史归档保留于 `final_deliverables/P3_stage1/` 不混用）。

## 包内清单摘要（共 624 个文件）

- `results/p3_t29/`：`fold_1` 至 `fold_4` × `{ppo, recurrentppo}` × 种子 `{42, 2024, 2026}` 共 **24 个 100,000 步（实际 100,352 步）阶段二正式无门限模型（`.zip`）**、`plan.json`、`candidates.csv` 及 24 份独立重载对账 `p3_checks.json`（含 `RecurrentPPO` `lstm_calls_verified`）；
- `results/p3_pair/`：开发折 `pilot` 配对核验与正式四折 `main`（四折共 **96 条**验证记录）的比例简单门限 `summary.csv`、`review.json` 及冻结台账；
- `config/`：冻结训练配置 `train_model_stage2_p3_frozen.json`（`v2_scale_invariant, τ=0.05, λ_conc=0.002`）、简单门限冻结表 `simple_threshold_frozen_stage2.json`（四折分别冻结 `a_min = 0.20 / 0.10 / 0.20 / 0.20`）与联合 G2A 冻结台账 `stage2_g2a_joint_freeze.json`；
- `docs/`：`module_stage2_p3_pilot.md`、`handoff_stage2_p3_pilot_v1.md` 与联合交接说明 `handoff_stage2_training_validation_v1.md`；
- `SHA256.json`：包内全部文件的逐项 SHA256 校验清单（测试集 `trade_data.csv` 全程严格零触碰）。
