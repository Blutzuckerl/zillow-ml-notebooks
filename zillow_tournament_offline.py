#!/usr/bin/env python3
"""Offline Zillow submission builder (no external dependencies).

Creates a valid Kaggle submission using clipped mean targets with
parcel- and year-aware fallback hierarchy:
1) parcel+year mean
2) parcel mean
3) year mean
4) global mean
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

TARGET_COL = "logerror"
DATE_COL = "transactiondate"
ID_COL = "parcelid"


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def parse_train_row(row: dict[str, str]) -> tuple[str, float, int]:
    parcel_id = row[ID_COL].strip()
    logerror = float(row[TARGET_COL])
    year = int(row[DATE_COL][:4])
    return parcel_id, logerror, year


def read_train_rows(path: Path) -> list[tuple[str, float, int]]:
    rows: list[tuple[str, float, int]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(parse_train_row(row))
    return rows


def build_stats(train_rows: list[tuple[str, float, int]]) -> dict:
    all_vals = sorted(v for _, v, _ in train_rows)
    p1 = percentile(all_vals, 0.01)
    p99 = percentile(all_vals, 0.99)

    def clip(v: float) -> float:
        if v < p1:
            return p1
        if v > p99:
            return p99
        return v

    global_sum = 0.0
    global_n = 0

    parcel_sum: dict[str, float] = defaultdict(float)
    parcel_n: dict[str, int] = defaultdict(int)

    year_sum: dict[int, float] = defaultdict(float)
    year_n: dict[int, int] = defaultdict(int)

    parcel_year_sum: dict[tuple[str, int], float] = defaultdict(float)
    parcel_year_n: dict[tuple[str, int], int] = defaultdict(int)

    for pid, val, year in train_rows:
        v = clip(val)
        global_sum += v
        global_n += 1

        parcel_sum[pid] += v
        parcel_n[pid] += 1

        year_sum[year] += v
        year_n[year] += 1

        ky = (pid, year)
        parcel_year_sum[ky] += v
        parcel_year_n[ky] += 1

    global_mean = global_sum / max(global_n, 1)

    parcel_mean = {k: parcel_sum[k] / parcel_n[k] for k in parcel_sum}
    year_mean = {k: year_sum[k] / year_n[k] for k in year_sum}
    parcel_year_mean = {k: parcel_year_sum[k] / parcel_year_n[k] for k in parcel_year_sum}

    return {
        "clip_low": p1,
        "clip_high": p99,
        "global_mean": global_mean,
        "parcel_mean": parcel_mean,
        "year_mean": year_mean,
        "parcel_year_mean": parcel_year_mean,
        "train_rows": global_n,
        "known_parcels": len(parcel_mean),
    }


def predict(pid: str, year: int, stats: dict) -> float:
    k = (pid, year)
    if k in stats["parcel_year_mean"]:
        return float(stats["parcel_year_mean"][k])
    if pid in stats["parcel_mean"]:
        return float(stats["parcel_mean"][pid])
    if year in stats["year_mean"]:
        return float(stats["year_mean"][year])
    return float(stats["global_mean"])


def build_submission(sample_path: Path, output_path: Path, stats: dict) -> None:
    with sample_path.open("r", encoding="utf-8", newline="") as fi:
        reader = csv.DictReader(fi)
        fieldnames = reader.fieldnames or []
        if not fieldnames or fieldnames[0] != "ParcelId":
            raise ValueError("sample_submission.csv has unexpected format")

        pred_cols = [c for c in fieldnames if c != "ParcelId"]

        with output_path.open("w", encoding="utf-8", newline="") as fo:
            writer = csv.DictWriter(fo, fieldnames=fieldnames)
            writer.writeheader()

            for row in reader:
                pid = row["ParcelId"].strip()
                out = {"ParcelId": pid}
                for col in pred_cols:
                    year = int(col[:4])
                    out[col] = f"{predict(pid, year, stats):.7f}"
                writer.writerow(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Zillow tournament submission")
    parser.add_argument("--data-dir", type=Path, default=Path("input"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_2016 = read_train_rows(args.data_dir / "train_2016_v2.csv")
    train_2017 = read_train_rows(args.data_dir / "train_2017.csv")
    train_rows = train_2016 + train_2017

    stats = build_stats(train_rows)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    submission_path = args.output_dir / f"submission_offline_{stamp}.csv"
    metrics_path = args.output_dir / f"metrics_offline_{stamp}.json"

    build_submission(args.data_dir / "sample_submission.csv", submission_path, stats)

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "offline_parcel_year_mean",
                "train_rows": stats["train_rows"],
                "known_parcels": stats["known_parcels"],
                "clip_low": stats["clip_low"],
                "clip_high": stats["clip_high"],
                "global_mean": stats["global_mean"],
                "year_mean": stats["year_mean"],
                "note": "Environment had no numpy/pandas/sklearn; used dependency-free fallback.",
            },
            f,
            indent=2,
        )

    print(f"submission written to: {submission_path}")
    print(f"metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
