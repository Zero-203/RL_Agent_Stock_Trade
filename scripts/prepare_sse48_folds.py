"""Cut the frozen SSE48 panel and benchmark into the stage-2 walk-forward folds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "train": ("train_data.csv", "train_index.csv"),
    "validation": ("val_data.csv", "val_index.csv"),
    "test": ("trade_data.csv", "test_index.csv"),
}
SOURCE_FILES = ("features_with_warmup.csv", "trade_data.csv", *(pair[1] for pair in FILES.values()))
LAG_COLUMNS = ("previous_close", "previous_close_date")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_indexes(source, code, expected_sessions):
    columns, by_date = None, {}
    for _, index_name in FILES.values():
        with (source / index_name).open(encoding="utf-8-sig", newline="") as file:
            rows = csv.DictReader(file)
            if columns is None:
                columns = rows.fieldnames
            if rows.fieldnames != columns:
                raise ValueError(f"Different benchmark columns in {index_name}")
            for row in rows:
                day = row["date"]
                close = float(row["close"])
                if day in by_date or row["code"] != code or not math.isfinite(close) or close <= 0:
                    raise ValueError(f"Invalid or repeated benchmark session {day} in {index_name}")
                by_date[day] = row
    if len(by_date) != expected_sessions or list(by_date) != sorted(by_date):
        raise ValueError("Source benchmark calendar is incomplete or out of order")
    return columns, by_date


def read_panel(path, dates, tickers):
    selected, previous_day, previous_close = {}, None, {}
    min_date, max_date = min(dates), max(dates)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if any(column in rows.fieldnames for column in LAG_COLUMNS):
            raise ValueError("Input must be the original warmup panel without lag columns")
        columns = [*rows.fieldnames, *LAG_COLUMNS]
        for day, group in groupby(rows, key=lambda row: row["date"]):
            daily = list(group)
            if previous_day is not None and day <= previous_day:
                raise ValueError(f"Stock panel dates are repeated or out of order at {day}")
            if [row["tic"] for row in daily] != tickers:
                raise ValueError(f"Missing, repeated or misordered ticker on {day}")
            if day in dates:
                if previous_day is None or any(row["feature_available"] != "True" for row in daily):
                    raise ValueError(f"Model features or prior history unavailable on {day}")
                for row in daily:
                    lag = previous_close[row["tic"]]
                    if not lag or not math.isfinite(float(lag)) or float(lag) <= 0:
                        raise ValueError(f"Invalid prior close for {row['tic']} on {day}")
                    row.update(previous_close=lag, previous_close_date=previous_day)
                selected[day] = daily
            elif min_date <= day <= max_date:
                raise ValueError(f"Stock calendar has a date absent from the benchmark: {day}")
            previous_day = day
            previous_close = {row["tic"]: row["close"] for row in daily}
    if list(selected) != list(dates):
        raise ValueError("Eligible stock and benchmark calendars differ")
    return columns, selected


def fold_dates(calendar, fold_id, spec, embargo_sessions):
    windows, boundaries = {}, {}
    for split in FILES:
        start, end = spec[split]
        try:
            left, right = calendar.index(start), calendar.index(end)
        except ValueError as error:
            raise ValueError(f"{fold_id} {split} boundary is not a source trading day") from error
        if left >= right:
            raise ValueError(f"{fold_id} {split} must contain at least two trading days")
        windows[split] = calendar[left:right + 1]
        boundaries[split] = (left, right)
    gaps = {}
    for left, right in (("train", "validation"), ("validation", "test")):
        end, start = boundaries[left][1], boundaries[right][0]
        if start - end - 1 != embargo_sessions:
            raise ValueError(f"{fold_id} {left}/{right} must have exactly {embargo_sessions} gap sessions")
        gaps[f"after_{left}"] = calendar[end + 1:start]
    if len(windows["test"]) != spec["test_sessions"]:
        raise ValueError(f"{fold_id} test session count differs from the stage-2 plan")
    return windows, gaps


def write_stock_slice(path, columns, dates, panel):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for day in dates:
            writer.writerows(panel[day])


def write_index_slice(path, columns, dates, index):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        first = peak = float(index[dates[0]]["close"])
        previous = None
        for day in dates:
            row = dict(index[day])
            close = float(row["close"])
            peak = max(peak, close)
            row.update(split_nav=close / first, split_drawdown=close / peak - 1,
                       split_daily_return="" if previous is None else close / previous - 1)
            writer.writerow(row)
            previous = close


def build_folds(source, output, config_path):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose an unused --output path.")
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    source_manifest_path = source / "dataset_manifest.json"
    source_manifest_bytes = source_manifest_path.read_bytes()
    source_manifest = json.loads(source_manifest_bytes)
    if source_manifest["dataset_name"] != config["source_dataset"]:
        raise ValueError("Source dataset identity differs from the stage-2 configuration")

    expected = source_manifest["outputs_sha256"]
    source_hashes = {name: sha256(source / name) for name in SOURCE_FILES}
    for name, actual in source_hashes.items():
        if actual != expected.get(name):
            raise ValueError(f"Source SHA256 differs from the frozen manifest: {name}")

    tickers = source_manifest["ordered_tickers"]
    if len(tickers) != config["stock_count"] or len(set(tickers)) != len(tickers):
        raise ValueError("The original frozen ticker universe is required")
    index_columns, index = read_indexes(source, config["benchmark_code"], config["source_sessions"])
    stock_columns, panel = read_panel(source / "features_with_warmup.csv", index, tickers)
    calendar = list(index)
    folds = {fold_id: fold_dates(calendar, fold_id, spec, config["embargo_sessions"])
             for fold_id, spec in config["folds"].items()}
    combined_test = [day for windows, _ in folds.values() for day in windows["test"]]
    with (source / "trade_data.csv").open(encoding="utf-8-sig", newline="") as file:
        original_test = list(dict.fromkeys(row["date"] for row in csv.DictReader(file)))
    if combined_test != original_test or len(set(combined_test)) != len(combined_test):
        raise ValueError("The four test folds must exactly match the original test calendar in order")

    provenance = {
        "source_dataset": config["source_dataset"],
        "source_manifest_sha256": hashlib.sha256(source_manifest_bytes).hexdigest(),
        "source_files_sha256": source_hashes,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }
    manifest = {"schema_version": 1, "dataset_name": config["output_dataset"], **provenance,
                "ordered_tickers": tickers, "stock_count": len(tickers),
                "benchmark_code": config["benchmark_code"], "embargo_sessions": config["embargo_sessions"],
                "previous_close_column": LAG_COLUMNS[0], "previous_close_date_column": LAG_COLUMNS[1],
                "test_calendar_matches_stage1": True, "test_valuation_sessions": len(combined_test),
                "test_within_fold_returns": len(combined_test) - len(folds), "folds": {}}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sse48_folds_", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        for fold_id, (windows, gaps) in folds.items():
            if not fold_id.startswith("fold_") or not fold_id[5:].isdigit():
                raise ValueError(f"Invalid fold ID: {fold_id}")
            folder = staging / fold_id
            folder.mkdir()
            splits, hashes = {}, {}
            for split, dates in windows.items():
                data_name, index_name = FILES[split]
                write_stock_slice(folder / data_name, stock_columns, dates, panel)
                write_index_slice(folder / index_name, index_columns, dates, index)
                for name in (data_name, index_name):
                    hashes[name] = sha256(folder / name)
                splits[split] = {"data_file": data_name, "index_file": index_name,
                                 "start": dates[0], "end": dates[-1], "sessions": len(dates),
                                 "rows": len(dates) * len(tickers), "stocks": len(tickers),
                                 "first_previous_close_date": panel[dates[0]][0]["previous_close_date"]}
            fold_manifest = {"schema_version": 1, "fold_id": fold_id, "dataset_name": fold_id,
                             **provenance, "source": source_manifest["source"], "ordered_tickers": tickers,
                             "stock_count": len(tickers), "price_basis": source_manifest["price_basis"],
                             "benchmark_code": config["benchmark_code"], "embargo": gaps,
                             "splits": splits, "outputs_sha256": hashes}
            write_json(folder / "dataset_manifest.json", fold_manifest)
            manifest["folds"][fold_id] = {"manifest": f"{fold_id}/dataset_manifest.json",
                                          "manifest_sha256": sha256(folder / "dataset_manifest.json"),
                                          "embargo": gaps, "splits": splits}
        write_json(staging / "folds_manifest.json", manifest)
        for name, expected_hash in source_hashes.items():
            if sha256(source / name) != expected_hash:
                raise RuntimeError(f"Source changed during build: {name}")
        if source_manifest_path.read_bytes() != source_manifest_bytes or config_path.read_bytes() != config_bytes:
            raise RuntimeError("Source manifest or configuration changed during build")
        os.rename(staging, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/sse48_stage2_folds.json")
    parser.add_argument("--source", type=Path, default=ROOT / "datasets/sse48_baostock_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/sse48_stage2")
    args = parser.parse_args()
    manifest = build_folds(args.source, args.output, args.config)
    for key, item in manifest["folds"].items():
        counts = " / ".join(str(split["sessions"]) for split in item["splits"].values())
        print(f"{key}: train / validation / test = {counts} sessions")
    print(f"{manifest['test_valuation_sessions']} test valuation days: {args.output / 'folds_manifest.json'}")


if __name__ == "__main__":
    main()
