"""Package the six completed P3 validation runs and the twelve P5 candidate records."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import zipfile

ROOT = Path(__file__).resolve().parents[1]
P4_COMMIT = "5aa6ae5e4f920603b2b72f588aec6b8a6e2e503a"
SEEDS = (42, 2024, 2026)
METRICS = (
    "total_return",
    "annual_return",
    "annual_volatility",
    "max_drawdown",
    "sharpe",
    "cumulative_cost",
    "trade_count",
    "gross_turnover",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(stage, p4_summary):
    universe = read_json(ROOT / "config/sse48_baostock_v2_universe.json")
    val_hash = universe["csv_sha256"]["val_data.csv"]
    refs = []
    files = {}
    seen = set()
    validations = {}
    validation_context = None
    registry = read_json(stage / "simple_selection.json")
    if registry["summary_sha256"] != digest(
        (stage / "simple_validation_summary.csv").read_bytes()
    ):
        raise ValueError("Simple threshold selection and validation summary differ")
    if registry["selection_status"] == "selected":
        frozen = read_json(ROOT / "config/simple_threshold_frozen_sse48.json")
        if frozen != {"q_min": registry["selected_q_min"]}:
            raise ValueError("Frozen simple threshold and selection record differ")
    for check in sorted((stage / "validation").glob("*/p3_checks.json")):
        replay = check.parent
        verify = read_json(check)
        train = ROOT / "results/train_model/sse48_baostock_v2" / verify["training_run"]
        manifest = read_json(train / "run_manifest.json")
        cfg = manifest["effective_config"]
        algorithm, seed = cfg["algorithm"], cfg["seed"]
        key = algorithm, seed
        if (
            key in seen
            or cfg["run_type"] != "main"
            or manifest["status"] != "completed"
        ):
            raise ValueError(f"Duplicate or non-formal model: {key}")
        if cfg["requested_timesteps"] != 100000 or cfg["actual_timesteps"] != 100352:
            raise ValueError(f"Unexpected budget: {key}")
        run = read_json(replay / "run_manifest.json")
        if (
            run["status"],
            run["split"],
            run["threshold_mode"],
            run["algorithm"],
            run["seed"],
        ) != ("completed", "validation", "none", algorithm, seed):
            raise ValueError(f"Wrong validation replay: {key}")
        if (
            cfg["data_hashes"]["val_csv"] != val_hash
            or run["input_sha256"]["data"] != val_hash
        ):
            raise ValueError(f"Validation data mismatch: {key}")
        if verify["dates"] != 485 or verify["fill_rows"] != 23232:
            raise ValueError(f"Incomplete validation trajectory: {key}")
        context = (
            run["environment"],
            run["environment_code_sha256"],
            {
                k: v
                for k, v in run["input_sha256"].items()
                if k not in ("model", "data")
            },
            float(run["annualization"]),
            float(run["risk_free_rate"]),
        )
        if validation_context is not None and context != validation_context:
            raise ValueError(f"Inconsistent P3 validation comparison: {key}")
        validation_context = context
        model = Path(manifest["artifacts"]["model_zip"])
        model_hash = digest(model.read_bytes())
        if (
            model_hash != verify["model_sha256"]
            or model_hash != run["input_sha256"]["model"]
        ):
            raise ValueError(f"Model file mismatch: {key}")
        with zipfile.ZipFile(model) as z:
            meta = json.loads(z.read("metadata.txt").decode().split("\n\n", 1)[1])
        if meta["run_id"] != manifest["run_id"] or meta["effective_config"] != cfg:
            raise ValueError(f"Model metadata mismatch: {key}")
        metrics = read_json(replay / "metrics.json")["strategy"]
        local_model = f"P3/{algorithm}_s{seed}/model/{model.name}"
        files[local_model] = model
        prefix = f"P3/{algorithm}_s{seed}/"
        for folder, subdir in (
            (train, "training"),
            (replay, "validation"),
            (Path(manifest["artifacts"]["tensorboard_log_dir"]), "training_logs"),
        ):
            for member in folder.rglob("*"):
                if member.is_file():
                    files[
                        prefix + subdir + "/" + member.relative_to(folder).as_posix()
                    ] = member
        for ext in (".resources.json", ".log"):
            member = stage / (f"{algorithm}_s{seed}" + ext)
            files[prefix + member.name] = member
        refs.append(
            {
                "owner": "P3",
                "algorithm": algorithm,
                "seed": seed,
                "split": "validation",
                "threshold_mode": "none",
                **{k: metrics[k] for k in METRICS},
                "data_sha256": val_hash,
                "model_sha256": model_hash,
                "model_source": local_model,
            }
        )
        validations[key] = replay
        seen.add(key)
    if seen != {(a, s) for a in ("ppo", "recurrentppo") for s in SEEDS}:
        raise ValueError(
            "Six completed and independently verified P3 models are required"
        )

    with p4_summary.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["threshold_mode"] != "none":
                continue
            a, s = row["algorithm"], int(row["seed"])
            context = (
                json.loads(row["environment"]),
                json.loads(row["environment_code_sha256"]),
                json.loads(row["reference_sha256"]),
                float(row["annualization"]),
                float(row["risk_free_rate"]),
            )
            if context != validation_context:
                raise ValueError(f"Inconsistent P4 validation comparison: {a}, {s}")
            if (
                (a, s) in seen
                or row["run_type"] != "main"
                or row["split"] != "validation"
                or row["data_sha256"] != val_hash
                or row["model_sha256"] != registry["model_hashes"].get(f"{a}:{s}")
            ):
                raise ValueError(f"Unexpected P4 reference: {a}, {s}")
            file_name = f"{a}_s{s}_t100k_lr0p0003_b256_buf100k_start1000_entauto0p1.zip"
            base = f"https://github.com/Zero-203/RL_Agent_Stock_Trade/blob/{P4_COMMIT}/final_deliverables/P4/01_trained_models/{a}/{file_name}"
            refs.append(
                {
                    "owner": "P4",
                    "algorithm": a,
                    "seed": s,
                    "split": "validation",
                    "threshold_mode": "none",
                    **{k: float(row[k]) if row[k] else None for k in METRICS},
                    "data_sha256": val_hash,
                    "model_sha256": row["model_sha256"],
                    "model_source": base,
                }
            )
            seen.add((a, s))
    if seen != {(a, s) for a in ("ppo", "recurrentppo", "sac", "tqc") for s in SEEDS}:
        raise ValueError("Twelve distinct candidates required")
    for p in ("simple_selection.json", "simple_validation_summary.csv"):
        files["protocol/" + p] = stage / p
    for p in (stage / "simple_validation").glob("*"):
        if p.is_dir():
            for name in ("run_manifest.json", "metrics.json"):
                files["protocol/simple_validation/" + p.name + "/" + name] = p / name
    files["protocol/p4_formal_validation_summary.csv"] = p4_summary
    for member in (stage / "interrupted").rglob("*"):
        if member.is_file():
            files[member.relative_to(stage).as_posix()] = member
    for item in (
        "docs/contracts/contract_p3_p4_experiment_v1.md",
        "docs/handoffs/handoff_p3_pilot_simple_v1.md",
        "config/train_model_p3_ppo.json",
        "config/simple_threshold_frozen_sse48.json",
        "config/sse48_baostock_v2_universe.json",
        "scripts/select_p3_simple.py",
        "scripts/validate_p3_replay.py",
        "scripts/package_p3_validation.py",
    ):
        files["protocol/" + item] = ROOT / item
    return refs, files, validations


def plot_validation(validations, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, algorithm in zip(axes, ("ppo", "recurrentppo")):
        for i, seed in enumerate(SEEDS):
            curve = pd.read_csv(
                validations[algorithm, seed] / "normalized_curves.csv",
                parse_dates=["date"],
            )
            ax.plot(curve.date, curve.strategy, label=f"Seed {seed}", lw=1.4)
            if i == 0:
                ax.plot(
                    curve.date,
                    curve.equal_weight,
                    color="black",
                    ls="--",
                    lw=1,
                    label="Equal weight",
                )
                ax.plot(
                    curve.date,
                    curve.market_index,
                    color="grey",
                    ls=":",
                    lw=1.4,
                    label="SSE 50 index",
                )
        ax.set_title("PPO" if algorithm == "ppo" else "RecurrentPPO")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Portfolio value / initial capital")
    axes[1].legend(fontsize=8)
    fig.suptitle("SSE48 | Validation, 2021–2022")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--p4-summary", type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage.resolve()
    refs, files, validations = collect(stage, args.p4_summary)
    refs.sort(key=lambda r: (r["owner"], r["algorithm"], r["seed"]))
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=list(refs[0]))
    writer.writeheader()
    writer.writerows(refs)
    candidates = stage / "P5_validation_candidates.csv"
    candidates.write_bytes(csv_buffer.getvalue().encode("utf-8-sig"))
    files[candidates.name] = candidates
    plot = stage / "P3_validation.png"
    plot_validation(validations, plot)
    files[plot.name] = plot
    summary = stage / "P3_validation_handoff.md"
    readme = [
        "# P3 正式模型验证交接",
        "",
        "P5 按 P5_validation_candidates.csv 核对 12 个无门限正式候选。表按角色、算法和种子排列，选中模型由 P5 记录并冻结。P3 模型位于各子目录的 model/，原始清单保留生成时的本机路径。P4 模型来源和指纹见候选表。",
        "",
        "P5 完成选择后，请回传选中的算法、随机种子、模型 SHA256、验证 Sharpe、选择规则和冻结时间。P3 按模型指纹核对记录，再启动六次无门限测试回测。",
        "",
        "验证期为 2021-01-04 至 2022-12-30，共 485 个交易日。P3 与 P4 使用相同的环境代码、股票次序、验证 CSV、等权股票池和指数参照。",
        "",
        "| 算法 | 种子 | 验证 Sharpe | 累计收益 | 最大回撤 | 累计换手 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in refs:
        sharpe = r["sharpe"]
        value = (
            "无效" if sharpe is None or not math.isfinite(sharpe) else f"{sharpe:.4f}"
        )
        readme.append(
            f"| {r['algorithm']} | {r['seed']} | {value} | {r['total_return']:.2%} | {r['max_drawdown']:.2%} | {r['gross_turnover']:.3f} |"
        )
    p3 = {(r["algorithm"], r["seed"]): r for r in refs if r["owner"] == "P3"}
    readme.extend(
        [
            "",
            "### 记忆对照的验证期结果",
            "",
            "| 指标 | PPO 三种子均值 ± 样本标准差 | RecurrentPPO 三种子均值 ± 样本标准差 | 配对差值（循环组减普通组，按种子 42 / 2024 / 2026） |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for metric, label, fmt in (
        ("total_return", "累计收益", ".2%"),
        ("sharpe", "Sharpe", ".4f"),
        ("max_drawdown", "最大回撤", ".2%"),
        ("gross_turnover", "累计换手", ".3f"),
        ("cumulative_cost", "累计费用", ".2f"),
    ):
        values = [[p3[a, s][metric] for s in SEEDS] for a in ("ppo", "recurrentppo")]
        if any(x is None or not math.isfinite(x) for xs in values for x in xs):
            readme.append(f"| {label} | 存在无效值 | 见逐种子记录 | — |")
            continue
        ordinary, recurrent = [f"{mean(xs):{fmt}} ± {stdev(xs):{fmt}}" for xs in values]
        paired = " / ".join(f"{b - a:+{fmt}}" for a, b in zip(*values))
        readme.append(f"| {label} | {ordinary} | {recurrent} | {paired} |")
    reference = read_json(validations["ppo", 42] / "metrics.json")
    readme.extend(
        [
            "",
            f"同区间 48 股等权持有累计收益 {reference['equal_weight']['total_return']:.2%}，上证 50 价格指数累计收益 {reference['market_index']['total_return']:.2%}。"
            "百分比指标的配对差值表示百分点变化，回撤以负值表示，数值更高代表回撤更浅。三个种子用于描述结果及其变化。",
        ]
    )
    selection = read_json(stage / "simple_selection.json")
    readme.extend(
        [
            "",
            "### 简单门限冻结记录",
            "",
            "| 候选 q_min | 六模型验证 Sharpe 均值 |",
            "| ---: | ---: |",
        ]
    )
    for candidate in selection["candidates"]:
        value = candidate["mean_sharpe"]
        score = "无效" if value is None else f"{value:.8f}"
        readme.append(f"| {candidate['q_min']} | {score} |")
    readme.append(
        f"\n冻结值为 q_min={selection['selected_q_min']}。"
        if selection["selection_status"] == "selected"
        else "\n未选出有效门限，详见选优记录。"
    )
    for path in sorted((stage / "interrupted").glob("*/run_manifest.json")):
        failed = read_json(path)
        readme.append(
            f"\n中断记录：{failed['run_id']}。{failed['error']['message']} "
            "原日志及清单位于 interrupted/，候选表仅收录通过回放校验的完整模型。"
        )
    readme.extend(
        [
            "",
            "P3 各模型的 validation/p3_checks.json 记录逐日账户和成交对账。protocol/simple_selection.json 记录简单门限的六模型验证选优结果。包内文件 SHA256 见 SHA256.json。此包覆盖训练和验证，未使用任何测试绩效。",
            "",
        ]
    )
    summary.write_text("\n".join(readme), encoding="utf-8")
    files[summary.name] = summary
    archive = stage / "P3_validation_handoff.zip"
    tmp = archive.with_suffix(".tmp")
    hashes = {}
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as z:
        for name, p in sorted(files.items()):
            data = p.read_bytes()
            z.writestr(name, data)
            hashes[name] = digest(data)
        z.writestr("SHA256.json", json.dumps(hashes, sort_keys=True, indent=2))
    with zipfile.ZipFile(tmp) as z:
        for name, h in hashes.items():
            if digest(z.read(name)) != h:
                raise RuntimeError(f"Archive verification failed: {name}")
    os.replace(tmp, archive)
    print(
        f"{archive} {len(refs)} candidates, {len(files)} verified members, SHA256 {digest(archive.read_bytes())}"
    )


if __name__ == "__main__":
    main()
