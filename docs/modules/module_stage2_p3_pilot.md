# 阶段二 P3 开发折实验与复核

## 范围及基线

本轮覆盖 T26 和 T28 中 P3 可独立复核的部分。G1 基线为 `P1_all@1f93dc3`。主工作分支 `P3_stage2` 使用 G1 原环境，`P3_stage2_ablation` 从 `4d5cf69` 分出，专供开发折比较原环境、金额动作和观测映射。环境源码指纹会写入模型，消融模型须在对应分支回放。T29 以 G2A 冻结后的公共环境和配置为准。

- 训练硬件为 RTX 5080 Laptop，PyTorch 2.8.0+cu128，SB3 与 sb3-contrib 均为 2.7.1。
- 用 P4 阶段一冻结的原始清单核对 7 份 CSV。四折数据两次生成共 29 个文件，逐文件 SHA256 一致。根清单为 `250f73066f7f4bdc3a9317c3967c2603e8f7fec0a672593c1573bb234324eaae`。交接时附原始清单、四折根清单及各折清单中的 24 份 CSV 指纹。跨机先比对 CSV 内容。
- Fold 1 和 Fold 2 各有 232 个验证日，分别覆盖 2022-01-04 至 2022-12-16 和 2023-01-03 至 2023-12-15。每个模型均从头训练，种子 42，请求 20,000 步，按 512 步 rollout 实际采样 20,480 步。
- 每折满现 100 万起步，买卖各收 0.1%。v2 采用 504 日随机训练回合，验证从首日连续回放。原 v1 采用原有全训练窗，故原环境与金额动作组之间同时存在训练回合差异，不能把两者差值全部归于动作映射。

## 12 月 15 日首轮 G2A 诊断

后续修复与候选参数见[阶段二 P3 开发折交接单](../handoffs/handoff_stage2_p3_pilot_v1.md)。下列结论只覆盖首轮。

**待修复。** 2 次 512 步短训与 28 次 Pilot 均完成重载、独立验证和逐股对账。每份回放检查 232 日及 11,088 个成交单元，所有成交量相同，最大账户绝对差为 5.83 × 10⁻¹⁰ 以内。15 份 RecurrentPPO 均通过隐藏状态传递及新回合重置检查。

- 28 次 Pilot 中有 2 次同时达到日均最大单股权重低于 20% 和有效持股数至少 10 的要求。Fold 2 金额动作组 PPO 为 13.24% 和 11.95。Fold 2 原环境 RecurrentPPO 为 8.48% 和 11.54，但平均股票仓位只有 43.65%，高低价股均未进入目标区间。
- 完整 v2 相对奖励下 16 次均未达到集中度要求。Fold 1 PPO 的低熵组最接近，最大权重 21.60%，有效持股数 8.40，高价股达到目标仓位的天数为零。额外补跑的低、高惩罚组均未通过。
- 按请求金额排序和成交日志逐笔核对，Fold 2 的 RecurrentPPO 惩罚组中，贵州茅台有 158 次正向动作、132 次整单位买入请求、0 次买入成交。轮到该股票时，132 次可用现金都低于含费单价。该组持仓集中和买单资金竞争需共同排查。
- 下一轮仅做修复对照，建议与 P4 先核对共同的单步调仓上限和各自的高价股未成交原因，再决定是否调整。P4 的阶段二 SAC/TQC 模型和候选拒绝率验收仍待交接。G2A 通过后再冻结配置和启动 24 次正式重训。

### 全部开发折结果

金额组和金额＋去量纲组使用绝对损益乘 0.0001。相对收益组使用完整 v2、λ=0。惩罚组和低熵组使用 λ=0.0015，低熵组 ent_coef=0.001，其余均为 0.01。低惩罚和高惩罚是 Fold 1 追加的小范围对照，λ 分别为 0.001 和 0.002。金额动作组均用 τ=0.05。低价和高价天数按估值日统计，当日至少一只对应价格组的股票达到净值的 2%–5% 即计一天。并行运行使各组耗时受到机器负载影响。

| 折 | 算法 | 对照 | 收益 % | Sharpe | Top-1 % | 有效持股数 | 仓位 % | 低价天数 | 高价天数 | 训练及验证秒数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ppo | 金额＋去量纲 | -8.61 | -0.43 | 26.03 | 6.36 | 98.44 | 26 | 97 | 256 |
| 1 | ppo | 金额 | -12.34 | -0.608 | 30.1 | 6.02 | 97.92 | 7 | 27 | 252 |
| 1 | ppo | v1 | -12.95 | -0.546 | 49.98 | 4.33 | 95.05 | 0 | 6 | 235 |
| 1 | ppo | 相对收益 | -11.51 | -0.428 | 31.83 | 5.68 | 98.84 | 65 | 20 | 130 |
| 1 | ppo | 低惩罚 | -19.77 | -1.029 | 25.9 | 7.0 | 98.93 | 42 | 0 | 245 |
| 1 | ppo | 低熵 | -15.79 | -0.796 | 21.6 | 8.4 | 98.91 | 147 | 0 | 196 |
| 1 | ppo | 惩罚 | -14.15 | -0.73 | 21.67 | 7.59 | 98.68 | 118 | 0 | 196 |
| 1 | ppo | 高惩罚 | -27.23 | -1.085 | 45.61 | 4.3 | 98.72 | 118 | 0 | 242 |
| 1 | recurrentppo | 金额＋去量纲 | -24.21 | -1.007 | 43.91 | 4.79 | 98.66 | 69 | 13 | 364 |
| 1 | recurrentppo | 金额 | 2.29 | 0.224 | 30.97 | 6.71 | 98.11 | 16 | 42 | 360 |
| 1 | recurrentppo | v1 | -7.36 | -0.142 | 91.93 | 1.11 | 96.75 | 0 | 0 | 313 |
| 1 | recurrentppo | 相对收益 | -10.71 | -0.511 | 42.79 | 4.44 | 98.49 | 8 | 14 | 251 |
| 1 | recurrentppo | 低惩罚 | -21.16 | -0.933 | 31.16 | 6.43 | 98.47 | 30 | 0 | 291 |
| 1 | recurrentppo | 低熵 | -12.45 | -0.426 | 43.24 | 4.43 | 98.63 | 48 | 19 | 311 |
| 1 | recurrentppo | 惩罚 | -10.17 | -0.56 | 28.66 | 5.97 | 98.78 | 22 | 12 | 305 |
| 1 | recurrentppo | 高惩罚 | -11.45 | -0.604 | 41.84 | 5.17 | 98.41 | 228 | 30 | 339 |
| 2 | ppo | 金额＋去量纲 | -11.05 | -0.356 | 55.65 | 3.58 | 98.63 | 58 | 14 | 263 |
| 2 | ppo | 金额 | -4.44 | -0.211 | 13.24 | 11.95 | 98.34 | 225 | 13 | 260 |
| 2 | ppo | v1 | -7.28 | -0.433 | 73.52 | 1.77 | 96.08 | 0 | 0 | 243 |
| 2 | ppo | 相对收益 | 12.82 | 0.833 | 55.71 | 3.49 | 98.69 | 88 | 0 | 206 |
| 2 | ppo | 低熵 | 15.8 | 0.83 | 47.67 | 4.35 | 98.48 | 27 | 34 | 243 |
| 2 | ppo | 惩罚 | 3.1 | 0.278 | 44.89 | 4.42 | 98.79 | 30 | 0 | 244 |
| 2 | recurrentppo | 金额＋去量纲 | -5.93 | -0.215 | 43.39 | 4.52 | 98.23 | 93 | 2 | 289 |
| 2 | recurrentppo | 金额 | 1.48 | 0.184 | 19.32 | 8.86 | 97.8 | 216 | 1 | 289 |
| 2 | recurrentppo | v1 | -3.82 | -0.575 | 8.48 | 11.54 | 43.65 | 0 | 0 | 270 |
| 2 | recurrentppo | 相对收益 | 19.59 | 1.043 | 28.91 | 5.8 | 96.92 | 39 | 0 | 337 |
| 2 | recurrentppo | 低熵 | -5.0 | -0.135 | 46.66 | 4.18 | 97.59 | 72 | 0 | 343 |
| 2 | recurrentppo | 惩罚 | -5.94 | -0.161 | 48.71 | 4.48 | 97.85 | 60 | 0 | 342 |

## 复现入口

在主工作树根目录执行。下列命令中的 Python 指已安装项目依赖的 GPU 解释器。数据生成器要求目标目录尚未创建。每个验证折单独调用等权基线，重新初始化现金和持仓。

```powershell
python scripts/prepare_sse48_folds.py --source datasets/sse48_baostock_v2
foreach ($fold in 'fold_1','fold_2','fold_3','fold_4') {
    python scripts/run_equal_weight_baseline.py --split validation --data "datasets/sse48_stage2/$fold/val_data.csv" --benchmark "datasets/sse48_stage2/$fold/val_index.csv" --train-config config/train_model_stage2_p3.json --output-root results/p3_stage2/equal_weight --output-name $fold --suspension-policy defer_reserved_cash --unit-mode integer_virtual_units
}
python scripts/train_template.py --config config/train_model_stage2_p3.json --dataset fold_1 --algorithm ppo --seed 42 --run-type pilot --timesteps 20000 --device cuda
python scripts/validate_p3_replay.py <run_manifest.json> --output-root results/p3_stage2/replay/pilot/fold_1 --benchmark datasets/sse48_stage2/fold_1/val_index.csv --equal-weight results/p3_stage2/equal_weight/fold_1/account_value.csv
python scripts/p3_stage2_diagnostics.py results/p3_stage2
```

训练和回放示例中的折与算法按实验表替换。`config/train_model_stage2_p3.json` 是零惩罚对照。对各变体单独复制配置，设置 `environment.concentration_lambda` 和对应算法的 `ent_coef`，并将模型、日志、训练结果和独立回放写入各自目录。训练归档名不含集中度惩罚参数，混用输出目录会遇到重名。主工作树执行下列命令可在相邻实验工作树复现三个早期对照。

```powershell
foreach ($variant in 'v1','amount_only','amount_and_observation') {
    python ../RL_Agent_Stock_Trade_p3_ablation/scripts/p3_environment_pilot.py $variant --data datasets/sse48_stage2 --baselines results/p3_stage2/equal_weight --output results/p3_stage2/ablation
}
```

## 等权基线与简单门限

每个验证折的初始现金、48 只股票的独立等额预算、取整、手续费、剩余现金和净值已核对。四折首日均无停牌股票，停牌延迟建仓由合成测试覆盖。各折独立起算，年度重置基线供 P4 核对和 P5 冻结后复用。

| 验证折 | 估值日数 | 建仓股票数 | 期末现金（元） | 累计收益 |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 232 | 48 | 1,183.22 | −5.29% |
| Fold 2 | 232 | 48 | 1,839.85 | +3.01% |
| Fold 3 | 232 | 48 | 1,848.11 | +30.04% |
| Fold 4 | 233 | 48 | 1,813.48 | +9.17% |

比例门限接口见[阶段二回测说明](module_stage2_backtest.md)。Fold 1 的 PPO 512 步模型在三档门限下均完成闭环接口检查。G2A 的门限验收另需 P4 提供同折 SAC、TQC 模型。按折用 `scripts/backtest.py batch` 指定验证集和同一模型的无门限、0.05、0.10、0.20 三档比例门限条件，再执行以下命令。

```powershell
python scripts/select_p3_simple.py <summary.csv> <review.json> --fold fold_1 --pilot
```

检查每个种子的首笔成交、活跃日、过滤率、总仓位和有效持股数。当前输出为逐折待复核记录。G2A 还需 P3/P4 确认近似空仓判定、拒绝率分母、缺失与并列处理、逐折跨算法汇总规则。正式重训和门限冻结以双方确认记录为准。
