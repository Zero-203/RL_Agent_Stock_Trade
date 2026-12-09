# 阶段二 SSE48 四折数据（T22）

输入为冻结的 BaoStock 数据集 `sse48_baostock_v2`。生成器读取 `features_with_warmup.csv`、原三个指数切片和 `trade_data.csv` 的测试日历，并校验输入与阶段一数据清单的 SHA256 一致。沿用固定 48 股的资产顺序、复权价格、技术指标、可交易状态和指数阶段标签。切分依据为[阶段二执行计划第 2 节](https://github.com/Zero-203/RL_Agent_Stock_Trade/blob/5ce4406423721db87baefb50dc3b3acaf29063d4/docs/阶段二开发、验证与测试执行计划.md#L18)。

## 生成

在项目根目录运行。源数据已位于当前仓库 `datasets/sse48_baostock_v2/` 时可以省略 `--source`。下面示例从相邻的阶段一工作树读取源数据。

```powershell
python scripts/prepare_sse48_folds.py --source '..\RL_Agent_Stock_Trade_backtest\datasets\sse48_baostock_v2'
```

脚本只使用 Python 标准库。默认读取 `config/sse48_stage2_folds.json`，输出到 `datasets/sse48_stage2/`。再次生成时用 `--output` 指定一个新目录。脚本先在临时目录生成整套数据并核验输入，全部写完才发布输出目录。

## 日期和文件

下表起止日期均包含在内。训练与验证之间、验证与测试之间各有 10 个市场交易日的隔离带，隔离日不出现在同折这两侧的样本中。历史滚动特征及上日收盘仍可使用此前已知行情。

| 折 | 训练 | 验证 | 测试 |
| --- | --- | --- | --- |
| `fold_1` | 2017-01-16 至 2021-12-17（1198 日） | 2022-01-04 至 2022-12-16（232 日） | 2023-01-03 至 2023-12-29（242 日） |
| `fold_2` | 2018-01-02 至 2022-12-16（1205 日） | 2023-01-03 至 2023-12-15（232 日） | 2024-01-02 至 2024-12-31（242 日） |
| `fold_3` | 2019-01-02 至 2023-12-15（1204 日） | 2024-01-02 至 2024-12-17（232 日） | 2025-01-02 至 2025-12-31（243 日） |
| `fold_4` | 2020-01-02 至 2024-12-17（1202 日） | 2025-01-02 至 2025-12-17（233 日） | 2026-01-05 至 2026-11-03（200 日） |

四折测试与阶段一 927 个估值日逐日一致。各折首日单独起算，合计有 923 条折内日收益。

```text
datasets/sse48_stage2/
  folds_manifest.json
  fold_1/ ... fold_4/
    dataset_manifest.json
    train_data.csv      train_index.csv
    val_data.csv        val_index.csv
    trade_data.csv      test_index.csv
```

每个指数切片的 `split_nav` 从 1 开始，`split_drawdown` 从 0 开始，首日 `split_daily_return` 为空。指数点位、原研究区间指标和市场阶段沿用阶段一数据。根清单记录原输入、配置及各折清单的 SHA256。每折清单记录全部切片的指纹、区间、行数、资产顺序和隔离日列表，清单中文件位置使用相对路径。

## 供训练和回测读取的字段

| 字段 | 含义 |
| --- | --- |
| `date`, `tic` | 模拟估值日和股票标识。数据按日期、冻结股票顺序排列。 |
| `close` | 当日复权模拟收盘价，保留原数据的数值和价格口径。 |
| `previous_close` | 原完整面板同一股票在上一市场交易日的 `close`，与当天 `close` 使用相同复权口径。先在完整面板计算，再切分。此列供 P1 的 v2 环境读取。 |
| `previous_close_date` | `previous_close` 的来源日期。它可能位于预热期或隔离带，例如 Fold 1 训练首日 `2017-01-16` 的来源是 `2017-01-13`。 |
| `tradable` 及原有特征 | 沿用源面板的列和值。遇停牌时，上日价格遵循原面板已有的估值口径。 |

折目录名为 `fold_1` 至 `fold_4`。训练配置的 `data.root_dir` 设为 `datasets/sse48_stage2`，运行训练时用 `--dataset fold_1` 等指定折。数据命名与 [P1 阶段二环境交接](../handoffs/handoff_stage2_environment_v1.md) 一致。
