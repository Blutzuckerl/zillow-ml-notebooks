#!/usr/bin/env python3
"""Competitive Zillow submission builder without external Python dependencies.

Approach:
- Year-specific target encoding over multiple property features
- Automatic feature-weight selection from holdout MAE
- Shrinkage to reduce overfitting on sparse groups
- Parcel-level fallback blended with group prediction
- Streaming prediction for full Kaggle sample_submission
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

TARGET_COL = "logerror"
DATE_COL = "transactiondate"
ID_COL = "parcelid"


FEATURE_NAMES = [
    "zip",
    "city",
    "county",
    "landuse",
    "bed",
    "bath",
    "room",
    "yearbuilt_dec",
    "sqft_bin",
    "lot_bin",
    "tax_bin",
    "geo",
    "zip_landuse",
    "city_landuse",
    "bed_bath",
    "zip_bed_bath",
    "geo_landuse",
]


def parse_float(value: str) -> Optional[float]:
    if value is None:
        return None
    v = value.strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def bin_threshold(x: Optional[float], thresholds: List[float]) -> str:
    if x is None:
        return ""
    for i, t in enumerate(thresholds):
        if x < t:
            return f"b{i}"
    return f"b{len(thresholds)}"


def percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    s = 0.0
    n = 0
    for a, b in zip(y_true, y_pred):
        s += abs(a - b)
        n += 1
    return s / max(n, 1)


def stable_holdout(pid: str, ratio: float) -> bool:
    # deterministic pseudo-random split by parcel id
    mod = int(pid) % 100
    return mod < int(ratio * 100)


@dataclass
class GroupStats:
    sums: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    def add(self, key: str, value: float) -> None:
        if not key:
            return
        self.sums[key] = self.sums.get(key, 0.0) + value
        self.counts[key] = self.counts.get(key, 0) + 1

    def mean_count(self, key: str) -> Optional[Tuple[float, int]]:
        c = self.counts.get(key)
        if not c:
            return None
        return self.sums[key] / c, c


@dataclass
class YearModel:
    year: int
    clip_low: float
    clip_high: float
    global_sum: float = 0.0
    global_count: int = 0
    parcel_sum: Dict[str, float] = field(default_factory=dict)
    parcel_count: Dict[str, int] = field(default_factory=dict)
    feature_stats: Dict[str, GroupStats] = field(default_factory=lambda: {f: GroupStats() for f in FEATURE_NAMES})

    def clip(self, v: float) -> float:
        if v < self.clip_low:
            return self.clip_low
        if v > self.clip_high:
            return self.clip_high
        return v

    @property
    def global_mean(self) -> float:
        return self.global_sum / max(self.global_count, 1)

    def add_obs(self, pid: str, target: float, feats: Dict[str, str]) -> None:
        y = self.clip(target)
        self.global_sum += y
        self.global_count += 1

        self.parcel_sum[pid] = self.parcel_sum.get(pid, 0.0) + y
        self.parcel_count[pid] = self.parcel_count.get(pid, 0) + 1

        for feat_name, key in feats.items():
            if key:
                self.feature_stats[feat_name].add(key, y)


@dataclass
class BlendConfig:
    k_by_feature: Dict[str, float]
    w_by_feature: Dict[str, float]
    parcel_k: float = 3.0
    parcel_blend: float = 0.35


def extract_features(row: List[str], idx: Dict[str, int]) -> Dict[str, str]:
    def get(col: str) -> str:
        i = idx.get(col)
        if i is None or i >= len(row):
            return ""
        return row[i].strip()

    z = get("regionidzip")
    city = get("regionidcity")
    county = get("regionidcounty")
    landuse = get("propertylandusetypeid")

    bed_f = parse_float(get("bedroomcnt"))
    bath_f = parse_float(get("bathroomcnt"))
    room_f = parse_float(get("roomcnt"))
    yb_f = parse_float(get("yearbuilt"))

    sqft_f = parse_float(get("calculatedfinishedsquarefeet"))
    if sqft_f is None:
        sqft_f = parse_float(get("finishedsquarefeet12"))

    lot_f = parse_float(get("lotsizesquarefeet"))
    tax_f = parse_float(get("taxvaluedollarcnt"))

    lat_f = parse_float(get("latitude"))
    lon_f = parse_float(get("longitude"))

    bed = ""
    if bed_f is not None:
        bed = str(max(0, min(10, int(round(bed_f)))))

    bath = ""
    if bath_f is not None:
        bath = str(max(0, min(20, int(round(bath_f * 2.0)))))

    room = ""
    if room_f is not None:
        room = str(max(0, min(20, int(round(room_f)))))

    yearbuilt_dec = ""
    if yb_f is not None:
        yearbuilt_dec = str(int(yb_f // 10) * 10)

    sqft_bin = bin_threshold(sqft_f, [700, 900, 1200, 1600, 2100, 2800, 3800, 5500, 8000])
    lot_bin = bin_threshold(lot_f, [2500, 4500, 6500, 9000, 13000, 20000, 35000, 70000, 150000])
    tax_bin = bin_threshold(tax_f, [75000, 125000, 175000, 260000, 400000, 650000, 1000000, 1700000, 3000000])

    geo = ""
    if lat_f is not None and lon_f is not None:
        geo = f"{int(lat_f) // 20000}_{int(lon_f) // 20000}"

    feats: Dict[str, str] = {
        "zip": z,
        "city": city,
        "county": county,
        "landuse": landuse,
        "bed": bed,
        "bath": bath,
        "room": room,
        "yearbuilt_dec": yearbuilt_dec,
        "sqft_bin": sqft_bin,
        "lot_bin": lot_bin,
        "tax_bin": tax_bin,
        "geo": geo,
        "zip_landuse": f"{z}|{landuse}" if z and landuse else "",
        "city_landuse": f"{city}|{landuse}" if city and landuse else "",
        "bed_bath": f"{bed}|{bath}" if bed and bath else "",
        "zip_bed_bath": f"{z}|{bed}|{bath}" if z and bed and bath else "",
        "geo_landuse": f"{geo}|{landuse}" if geo and landuse else "",
    }

    return feats


def read_train_targets(path: Path) -> Tuple[Dict[str, List[float]], List[float]]:
    by_pid: Dict[str, List[float]] = {}
    all_vals: List[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row[ID_COL].strip()
            y = float(row[TARGET_COL])
            all_vals.append(y)
            by_pid.setdefault(pid, []).append(y)
    return by_pid, all_vals


def split_pid_targets(
    by_pid: Dict[str, List[float]],
    clip_low: float,
    clip_high: float,
    holdout_ratio: float,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    train: Dict[str, List[float]] = {}
    hold: Dict[str, List[float]] = {}

    for pid, vals in by_pid.items():
        clipped = [max(clip_low, min(clip_high, v)) for v in vals]
        if stable_holdout(pid, holdout_ratio):
            hold[pid] = clipped
        else:
            train[pid] = clipped

    return train, hold


def build_model_from_properties(
    properties_path: Path,
    model: YearModel,
    pid_targets: Dict[str, List[float]],
    holdout_pids: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Dict[str, str]]:
    holdout_feats: Dict[str, Dict[str, str]] = {}

    needed_pids = set(pid_targets.keys())
    if holdout_pids:
        needed_pids.update(holdout_pids.keys())

    with properties_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        pid_i = idx[ID_COL]

        for row in reader:
            pid = row[pid_i].strip()
            if pid not in needed_pids:
                continue

            feats = extract_features(row, idx)

            if pid in pid_targets:
                for y in pid_targets[pid]:
                    model.add_obs(pid, y, feats)

            if holdout_pids and pid in holdout_pids:
                holdout_feats[pid] = feats

    return holdout_feats


def single_feature_pred(model: YearModel, feature: str, key: str, k: float) -> float:
    g = model.global_mean
    if not key:
        return g

    mc = model.feature_stats[feature].mean_count(key)
    if mc is None:
        return g

    m, c = mc
    shrink = c / (c + k)
    return g + shrink * (m - g)


def predict_group(model: YearModel, feats: Dict[str, str], cfg: BlendConfig) -> float:
    g = model.global_mean

    num = 0.0
    den = 0.0

    for feat, w in cfg.w_by_feature.items():
        key = feats.get(feat, "")
        if not key:
            continue
        mc = model.feature_stats[feat].mean_count(key)
        if mc is None:
            continue
        m, c = mc
        k = cfg.k_by_feature.get(feat, 40.0)
        shrink = c / (c + k)
        delta = shrink * (m - g)
        num += w * delta
        den += w

    if den <= 0.0:
        return g
    return g + (num / den)


def predict_final(model: YearModel, pid: str, feats: Dict[str, str], cfg: BlendConfig) -> float:
    group_pred = predict_group(model, feats, cfg)

    c = model.parcel_count.get(pid, 0)
    if c <= 0:
        return group_pred

    p_mean = model.parcel_sum[pid] / c
    g = model.global_mean
    p_shrink = c / (c + cfg.parcel_k)
    parcel_pred = g + p_shrink * (p_mean - g)

    blend = cfg.parcel_blend if c >= 2 else (cfg.parcel_blend * 0.65)
    return blend * parcel_pred + (1.0 - blend) * group_pred


def tune_feature_weights(
    model: YearModel,
    holdout_rows: List[Tuple[str, float, Dict[str, str]]],
) -> Tuple[BlendConfig, Dict[str, float], float, float]:
    y_true = [r[1] for r in holdout_rows]
    baseline = [model.global_mean for _ in holdout_rows]
    baseline_mae = mae(y_true, baseline)

    k_grid = [5.0, 12.0, 25.0, 50.0, 90.0, 150.0]

    best_k: Dict[str, float] = {}
    improv: Dict[str, float] = {}

    for feat in FEATURE_NAMES:
        best_mae = 1e9
        best = 40.0
        for k in k_grid:
            preds = [single_feature_pred(model, feat, r[2].get(feat, ""), k) for r in holdout_rows]
            m = mae(y_true, preds)
            if m < best_mae:
                best_mae = m
                best = k
        best_k[feat] = best
        improv[feat] = max(0.0, baseline_mae - best_mae)

    sorted_feats = sorted(improv.items(), key=lambda x: x[1], reverse=True)
    active = [f for f, imp in sorted_feats if imp > 0.00005][:10]

    if not active:
        active = ["zip", "city", "county", "landuse", "geo"]

    raw_w = {f: (improv.get(f, 0.00001) + 1e-6) ** 2 for f in active}
    w_sum = sum(raw_w.values())
    w = {f: raw_w[f] / w_sum for f in active}

    cfg = BlendConfig(k_by_feature={f: best_k[f] for f in active}, w_by_feature=w, parcel_k=3.0, parcel_blend=0.35)

    tuned_preds = [predict_group(model, r[2], cfg) for r in holdout_rows]
    tuned_mae = mae(y_true, tuned_preds)

    return cfg, improv, baseline_mae, tuned_mae


class PropertyStream:
    """Sorted stream lookup by parcel id."""

    def __init__(self, path: Path):
        self.file = path.open("r", encoding="utf-8", newline="")
        self.reader = csv.reader(self.file)
        header = next(self.reader)
        self.idx = {name: i for i, name in enumerate(header)}
        self.pid_i = self.idx[ID_COL]
        self.current_row: Optional[List[str]] = None
        self.current_pid: Optional[int] = None
        self._advance()

    def _advance(self) -> None:
        try:
            self.current_row = next(self.reader)
            self.current_pid = int(self.current_row[self.pid_i])
        except StopIteration:
            self.current_row = None
            self.current_pid = None

    def get_features(self, pid: str) -> Dict[str, str]:
        target = int(pid)
        while self.current_pid is not None and self.current_pid < target:
            self._advance()

        if self.current_pid == target and self.current_row is not None:
            return extract_features(self.current_row, self.idx)
        return {}

    def close(self) -> None:
        self.file.close()


def build_year_model(
    year: int,
    train_path: Path,
    props_path: Path,
    holdout_ratio: float,
) -> Tuple[YearModel, BlendConfig, Dict[str, float]]:
    by_pid_raw, all_vals = read_train_targets(train_path)
    sorted_vals = sorted(all_vals)
    clip_low = percentile(sorted_vals, 0.01)
    clip_high = percentile(sorted_vals, 0.99)

    pid_train, pid_hold = split_pid_targets(by_pid_raw, clip_low, clip_high, holdout_ratio)

    holdout_model = YearModel(year=year, clip_low=clip_low, clip_high=clip_high)
    holdout_feats = build_model_from_properties(props_path, holdout_model, pid_train, holdout_pids=pid_hold)

    holdout_rows: List[Tuple[str, float, Dict[str, str]]] = []
    for pid, ys in pid_hold.items():
        feats = holdout_feats.get(pid, {})
        for y in ys:
            holdout_rows.append((pid, y, feats))

    cfg, improv, baseline_mae, tuned_mae = tune_feature_weights(holdout_model, holdout_rows)

    final_model = YearModel(year=year, clip_low=clip_low, clip_high=clip_high)
    build_model_from_properties(props_path, final_model, {
        pid: [max(clip_low, min(clip_high, y)) for y in ys] for pid, ys in by_pid_raw.items()
    })

    metrics = {
        "year": year,
        "rows": len(all_vals),
        "parcel_count": len(final_model.parcel_count),
        "clip_low": clip_low,
        "clip_high": clip_high,
        "global_mean": final_model.global_mean,
        "holdout_ratio": holdout_ratio,
        "holdout_rows": len(holdout_rows),
        "holdout_baseline_mae": baseline_mae,
        "holdout_tuned_mae": tuned_mae,
        "active_features": list(cfg.w_by_feature.keys()),
        "feature_weights": cfg.w_by_feature,
        "feature_k": cfg.k_by_feature,
        "feature_improvement": {k: v for k, v in sorted(improv.items(), key=lambda x: x[1], reverse=True)},
        "parcel_blend": cfg.parcel_blend,
        "parcel_k": cfg.parcel_k,
    }

    return final_model, cfg, metrics


def write_submission(
    sample_path: Path,
    out_path: Path,
    model_2016: YearModel,
    cfg_2016: BlendConfig,
    model_2017: YearModel,
    cfg_2017: BlendConfig,
    props_2016_path: Path,
    props_2017_path: Path,
) -> None:
    ps16 = PropertyStream(props_2016_path)
    ps17 = PropertyStream(props_2017_path)

    with sample_path.open("r", encoding="utf-8", newline="") as fi, out_path.open("w", encoding="utf-8", newline="") as fo:
        reader = csv.DictReader(fi)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("sample submission is empty")

        writer = csv.DictWriter(fo, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            pid = row["ParcelId"].strip()

            feats16 = ps16.get_features(pid)
            feats17 = ps17.get_features(pid)

            p16 = predict_final(model_2016, pid, feats16, cfg_2016)
            p17 = predict_final(model_2017, pid, feats17, cfg_2017)

            out = {"ParcelId": pid}
            out["201610"] = f"{p16:.7f}"
            out["201611"] = f"{p16:.7f}"
            out["201612"] = f"{p16:.7f}"
            out["201710"] = f"{p17:.7f}"
            out["201711"] = f"{p17:.7f}"
            out["201712"] = f"{p17:.7f}"
            writer.writerow(out)

    ps16.close()
    ps17.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Competitive Zillow submission (stdlib only)")
    p.add_argument("--data-dir", type=Path, default=Path("input"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--holdout-ratio", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model16, cfg16, m16 = build_year_model(
        2016,
        args.data_dir / "train_2016_v2.csv",
        args.data_dir / "properties_2016.csv",
        args.holdout_ratio,
    )

    model17, cfg17, m17 = build_year_model(
        2017,
        args.data_dir / "train_2017.csv",
        args.data_dir / "properties_2017.csv",
        args.holdout_ratio,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    submission_path = args.output_dir / f"submission_competitive_{stamp}.csv"
    metrics_path = args.output_dir / f"metrics_competitive_{stamp}.json"

    write_submission(
        args.data_dir / "sample_submission.csv",
        submission_path,
        model16,
        cfg16,
        model17,
        cfg17,
        args.data_dir / "properties_2016.csv",
        args.data_dir / "properties_2017.csv",
    )

    metrics = {
        "method": "target_encoding_blend_stdlib",
        "created_utc": stamp,
        "year_2016": m16,
        "year_2017": m17,
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"submission written to: {submission_path}")
    print(f"metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
