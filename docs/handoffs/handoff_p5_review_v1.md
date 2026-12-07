## 一、P5 选优复现与汇总交接单（验证期已完成）

2026 年 12 月 7 日，基于小组 main 的 `1a05467`。正式测试尚未收到。本单可供 P1/P2 核验、P3/P4 准备正式交付、P6 整理材料。接收确认与个人签字待相关成员填写。

### 1 可直接复核的工作

| 项目 | 已验证内容 | 证据 |
| --- | --- | --- |
| 正式选优 | 12 个模型中 PPO 2024 无门限唯一最高，验证 Sharpe −0.044642。冻结时间和模型字节指纹保持不变 | [冻结单](handoff_p5_selection_v1.md) |
| 独立核算 | 从 12 条账户曲线按 484 个收益区间、样本标准差、零无风险利率和 252 年化重新计算，全部与归档一致至绝对误差 $10^{-12}$ 内 | [逐项复算与基线指标](../../final_deliverables/P5/review_v1/validation_check.json) |
| 复现 | 核对 36 份归档完整账本，重跑 24 项验证条件。新回放与前次本机的模型、账户、动作指纹及指标一致，两种参照均核对 24 项 | [本次检查](../../final_deliverables/P5/review_v1/replay_check.json) · [跨平台差异](handoff_p5_reproduction_v1.md) |
| 探索性分析 | TQC 三种子平均 Sharpe −0.1089，样本标准差 0.0331。选取居中的 2026 作补充代表 | [规则、敏感性与限制](handoff_p5_stability_v1.md) |
| 正式验收准备 | 24 项身份、18 组配对、独立基线重建、正式及补充输出已联调。合成验收不能代替真实样本外评价 | [接收清单](../../final_deliverables/P5/test_intake_v1/expected_runs.csv) |

### 2 各成员下一步

- [ ] P1/P2 核对模型身份。P2 独立复算选优并记录日期、代码版本、候选数、第一名、指纹、偏差及结论。下方命令可供对照，运行脚本不代表本人签字。
- [ ] P3 确认冻结单并回传 P0/P1 共 6 项，P4 回传 S0/S1/S2/T0/T1/T2 共 18 项。每项至少交付运行清单、账户、动作、持仓、成交和指标。建议保留完整运行目录、失败与重试记录。不同平台结果需要单独说明。
- [ ] 数据与基线负责人提供冻结版 trade_data.csv、test_index.csv 和独立的同池等权测试目录。目录须含 run_manifest.json、account_value.csv、holdings.csv、trades.csv、metrics.json、normalized_curves.csv。基线使用整数复权单位、初始资金 100 万、买入费率 0.001、停牌资金保留至首次可交易日。策略如嵌入等权参照，名称用 equal_weight。
- [ ] P5 核验实际交付、抽查异常、记录处理和复核人。若有多次运行，请原负责人按协议确认采用哪一版并保留所有记录，禁止按收益挑选。
- [ ] P6 核对汇总表及图表来源，记录接收日期和版本。正式选优只复用 P0 2024 一条轨迹，补充实验单列。两者均不增加主实验样本数。

### 3 从仓库根目录运行

先确保 P3、P4 的原始验证归档和 P5 文件齐全。在项目环境执行。前两条只需验证期材料，后两条的路径须替换为本地正式文件。

```bash
python scripts/verify_p5_delivery.py
python scripts/reproduce_p5_validation.py

python scripts/audit_p5_test.py /path/P3 /path/P4 --market /path/trade_data.csv
python scripts/prepare_p5_handoff.py /path/P3 /path/P4 --market /path/trade_data.csv --index /path/test_index.csv --baseline /path/equal_weight_test
```

第一条只读核对冻结文件、12 条曲线、登记清单、补充统计与验证基线。第二条实际重放模型，保存逐笔证据。第三条支持分批收件。最后一条会再次核对全部策略，校验测试行情与指数指纹、逐日重建等权仓位和资金，并检查各策略已附的基线指标。策略缺少内嵌参照时，统一按独立曲线对齐，覆盖数另记。缺项、指纹冲突或对账失败时不发布完整交接目录。

成功后在 results/p5_handoff 下生成独立目录。转交前检查本地路径信息，并连同可访问的源账本位置一并交付。

| 文件 | 用途 |
| --- | --- |
| handoff.json | 正式模型、来源、各文件 SHA256，状态为自动检查通过、待人工复核 |
| formal_account.csv、formal_metrics.csv、formal_vs_references.csv | 冻结账户原件、三方指标、逐日净值对照 |
| references.json | 两种基线的指标、来源、嵌入覆盖数，以及 MACD 恰等于 1 的行数。若非零，需检查原环境的首指标交易限制 |
| strategies/ | 每项检查、可选文件缺失和 18 项门限配对差值。版本一致也要核对实际运行平台 |
| exploratory/ | 固定代表、TQC 三种子和四算法统计，保留无定义值 |

自动核验依赖真实的运行清单，不能证明提交人身份、运行时钟或全部代码来源。正式阶段仍需核对运行日志、重试说明、跨平台差异及 P2 意见。分阶段统计和压力案例由 P6 统一汇总。

## 二、供课程报告与演示使用的材料

课程计划要求等案例或模板到位再统稿。以下仅整理 P5 的事实、图表和可复现入口。

| 作业条目 | P5 可提供的素材 |
| --- | --- |
| 第 4 项关键算法 | [一次固定选优协议](../contracts/contract_p5_selection_v1.md)。按完整精度验证 Sharpe 选一个已训练模型，冻结后复用对应无门限轨迹。未进行动态切换或动作融合 |
| 第 5 项程序说明 | 上述命令，及 scripts/select_ensemble.py、scripts/analyze_p5_stability.py。已有冻结记录无需重复发布 |
| 第 6 项运行结果 | [12 项候选](../../final_deliverables/P5/selection_v1/validation_candidates.csv)、[复算原始输出](../../final_deliverables/P5/review_v1/validation_check.json)、[首次成交差异](../../final_deliverables/P5/reproduction_v1/comparison.csv)。正式收益与截图待收到实际结果后补入 |
| 第 7 项演示 | [跨平台对照图](../../final_deliverables/P5/reproduction_v1/validation_sharpe.png)、[跨种子对照图](../../final_deliverables/P5/stability_v1/stability.png)。建议分别回答“能否复现选中模型”和“换种子是否仍稳定” |
| 第 8 项个人总结素材 | P5 负责候选核验、一次选优、冻结登记、独立复现、异常定位和结果接收。可讨论并列买单、跨种子方差、选择偏差。个人体会及实际沟通由本人补充 |

建议表述为“验证期单次最高分来自 PPO 2024，TQC 在三个种子上的平均表现和稳定性更好。两位代表均落后于同池等权。留出种子时均值法与扣除标准差的规则选择相同，尚无证据支持额外惩罚的独立收益”。仅有三个种子，同一段行情反复使用，不能据此判断未来表现。

必须同时披露固定股票池的事后筛选、同收盘观察与成交、跨平台并列订单顺序以及旧环境末日重复奖励。末日重复影响训练信号，账户曲线仍只有一次末日收益。历史模型影响幅度未知，不能把修正后的试跑结果替换进正式表。
