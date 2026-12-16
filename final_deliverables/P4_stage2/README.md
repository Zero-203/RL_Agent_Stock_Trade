# P4 阶段二交付包

- 负责成员：P4（门限组：`SAC`、`TQC`、推理期闭环 `Critic` 门限、同池 48 股年度重置等权基线）
- 阶段：阶段二（`T27–T30` & `G2` 正式重训、分折门限冻结与基线交接）
- 权威归档：`P4_stage2.zip`（大小：`93.70 MB`，SHA256：`a57b7e011f1a864d12feb8d7b3c4c3a70f815d86a88a043ed286deabca4dc50c`）
- 使用状态：**阶段二现行正式交付**（供 P5 执行 `T31` 逐折无门限新模型选优、`G3` 四折双冻结与 `T32` 统一测试回放，供 P6 执行 `T34` 统一报告汇总；阶段一历史归档保留于 `final_deliverables/P4_stage1/` 不混用）。

## 包内清单摘要（共 395 个文件）

- `trained_models/`：`fold_1` 至 `fold_4` × `{sac, tqc}` × 种子 `{42, 2024, 2026}` 共 **24 个 100,000 步阶段二正式无门限模型（`.zip`）**；
- `training_data/`：冻结训练配置 `config/train_model_stage2_p4.json`（`v2_scale_invariant, τ=0.05, λ_conc=0.002, ent_coef=auto_0.1, TQC drop=4`）、年度重置等权配置 `config/equal_weight_stage2.json`、分折冻结门限总表 `config/critic_threshold_frozen_stage2.json`、四折清单指纹与 24 份训练 `run_manifest.json`；
- `backtest_data/`：四折年度重置等权验证集结果、24 份无门限验证回测产物、8 份分折 `p4_val_closed_loop_v2` Critic 门限选优审计 JSON（`critic_threshold_selected_<fold>_<algo>.json`）、24 份 Critic `Δ(s,a)` 扫描与闭环诊断、获选门限配对验证回测，以及 `T28/G2A` 20 组 Pilot 消融汇总；
- `charts/`：4 张 300-DPI 阶段二验证净值、去量纲分散度消融、门限配对增益与 `Δ(s,a)` 分布汇总图；
- `analysis/`：`module_stage2_p4_sac_tqc.md` 与 `handoff_stage2_training_validation_v1.md`；
- `manifest_sha256.json`：包内全部文件的逐项 SHA256 校验清单（测试集 `trade_data.csv` 全程严格零触碰）。
