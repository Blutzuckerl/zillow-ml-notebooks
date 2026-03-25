#!/usr/bin/env python3
"""Tournament-ready Zillow pipeline.

Builds a model on train_2016_v2 + train_2017, validates with MAE,
and writes a Kaggle-compatible submission for:
201610, 201611, 201612, 201710, 201711, 201712.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold


TARGET_COL = "logerror"
ID_COL = "parcelid"
DATE_COL = "transactiondate"


@dataclass
class ValidationResult:
    baseline_mae: float
    fold_mae: list[float]

    @property
    def cv_mae(self) -> float:
        return float(np.mean(self.fold_mae))


class ZillowFeatureEncoder:
    """Deterministic feature builder for train/inference parity."""

    def __init__(self) -> None:
        self.kept_cols: list[str] = []
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.numeric_medians: dict[str, float] = {}
        self.category_maps: dict[str, dict[str, int]] = {}
        self.feature_order: list[str] = []
        self.is_fitted = False

    def _build_raw_frame(self, df: pd.DataFrame, date_override: str | None = None) -> pd.DataFrame:
        drop_cols = [c for c in [TARGET_COL, ID_COL, DATE_COL] if c in df.columns]
        raw = df.drop(columns=drop_cols, errors="ignore").copy()

        if date_override is None:
            dt = pd.to_datetime(df.get(DATE_COL), errors="coerce")
        else:
            dt = pd.to_datetime(pd.Series(date_override, index=df.index), errors="coerce")

        raw["transaction_year"] = dt.dt.year
        raw["transaction_month"] = dt.dt.month
        raw["transaction_quarter"] = dt.dt.quarter

        return raw

    def fit(self, df: pd.DataFrame) -> "ZillowFeatureEncoder":
        raw = self._build_raw_frame(df)

        missing_rate = raw.isna().mean()
        non_missing_cols = [c for c in raw.columns if float(missing_rate[c]) < 0.995]
        raw = raw[non_missing_cols]

        self.kept_cols = [c for c in raw.columns if raw[c].nunique(dropna=True) > 1]
        raw = raw[self.kept_cols]

        self.numeric_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
        self.categorical_cols = [c for c in raw.columns if c not in self.numeric_cols]

        num_df = raw[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        self.numeric_medians = {k: float(v) if pd.notna(v) else 0.0 for k, v in num_df.median().items()}

        self.category_maps = {}
        for col in self.categorical_cols:
            vals = raw[col].astype("string").fillna("__MISSING__")
            uniques = pd.Index(vals.unique())
            self.category_maps[col] = {str(v): i for i, v in enumerate(uniques)}

        self.feature_order = self.numeric_cols + self.categorical_cols
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame, date_override: str | None = None) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Feature encoder must be fitted before transform().")

        raw = self._build_raw_frame(df, date_override=date_override)

        for col in self.kept_cols:
            if col not in raw.columns:
                raw[col] = np.nan
        raw = raw[self.kept_cols]

        out: dict[str, pd.Series] = {}

        for col in self.numeric_cols:
            ser = pd.to_numeric(raw[col], errors="coerce")
            out[col] = ser.fillna(self.numeric_medians.get(col, 0.0)).astype("float32")

        for col in self.categorical_cols:
            ser = raw[col].astype("string").fillna("__MISSING__")
            mapping = self.category_maps[col]
            out[col] = ser.map(mapping).fillna(-1).astype("int32")

        features = pd.DataFrame(out, index=df.index)
        return features[self.feature_order]


def make_model(random_state: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.03,
        max_iter=450,
        max_depth=8,
        min_samples_leaf=64,
        l2_regularization=0.15,
        random_state=random_state,
    )


def validate_model(X: pd.DataFrame, y: pd.Series, model, folds: int, random_state: int) -> ValidationResult:
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)

    baseline = np.full_like(y.values, float(y.mean()), dtype=float)
    baseline_mae = float(mean_absolute_error(y, baseline))

    fold_mae: list[float] = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        m = clone(model)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_va)

        mae = float(mean_absolute_error(y_va, pred))
        print(f"fold {fold}/{folds} MAE: {mae:.6f}")
        fold_mae.append(mae)

    return ValidationResult(baseline_mae=baseline_mae, fold_mae=fold_mae)


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_2016 = pd.read_csv(data_dir / "train_2016_v2.csv")
    train_2017 = pd.read_csv(data_dir / "train_2017.csv")
    props_2016 = pd.read_csv(data_dir / "properties_2016.csv", low_memory=False)
    props_2017 = pd.read_csv(data_dir / "properties_2017.csv", low_memory=False)
    sample = pd.read_csv(data_dir / "sample_submission.csv")

    train_2016[DATE_COL] = pd.to_datetime(train_2016[DATE_COL], errors="coerce")
    train_2017[DATE_COL] = pd.to_datetime(train_2017[DATE_COL], errors="coerce")

    return train_2016, train_2017, props_2016, props_2017, sample


def build_training_frame(
    train_2016: pd.DataFrame,
    train_2017: pd.DataFrame,
    props_2016: pd.DataFrame,
    props_2017: pd.DataFrame,
) -> pd.DataFrame:
    merged_2016 = train_2016.merge(props_2016, on=ID_COL, how="left")
    merged_2017 = train_2017.merge(props_2017, on=ID_COL, how="left")
    train_df = pd.concat([merged_2016, merged_2017], axis=0, ignore_index=True)

    # Robust clipping against outliers while preserving most target signal.
    lo, hi = np.percentile(train_df[TARGET_COL].values, [1, 99])
    train_df[TARGET_COL] = train_df[TARGET_COL].clip(lo, hi)

    return train_df


def make_submission_base(
    sample: pd.DataFrame,
    props_2016: pd.DataFrame,
    props_2017: pd.DataFrame,
) -> pd.DataFrame:
    score_props = pd.concat([props_2016, props_2017], axis=0, ignore_index=True)
    score_props = score_props.drop_duplicates(subset=[ID_COL], keep="last")

    sub_base = sample[["ParcelId"]].rename(columns={"ParcelId": ID_COL})
    return sub_base.merge(score_props, on=ID_COL, how="left")


def create_submission(
    model,
    encoder: ZillowFeatureEncoder,
    sample: pd.DataFrame,
    score_df: pd.DataFrame,
) -> pd.DataFrame:
    submission = sample.copy()

    prediction_cols = [c for c in submission.columns if c != "ParcelId"]
    for col in prediction_cols:
        pred_date = f"{col[:4]}-{col[4:]}-01"
        X_pred = encoder.transform(score_df, date_override=pred_date)
        submission[col] = model.predict(X_pred).astype(np.float32)

    return submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zillow Tournament Pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("input"), help="Directory containing Zillow CSV files")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for metrics and submission")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=0,
        help="Optional downsampling for faster experiments; 0 uses full training set",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_2016, train_2017, props_2016, props_2017, sample = load_data(args.data_dir)
    train_df = build_training_frame(train_2016, train_2017, props_2016, props_2017)

    if args.max_train_rows > 0 and args.max_train_rows < len(train_df):
        train_df = train_df.sample(n=args.max_train_rows, random_state=args.random_state).reset_index(drop=True)
        print(f"using downsampled training rows: {len(train_df)}")

    encoder = ZillowFeatureEncoder().fit(train_df)
    X = encoder.transform(train_df)
    y = train_df[TARGET_COL].astype("float32")

    model = make_model(args.random_state)
    validation = validate_model(X, y, model, folds=args.folds, random_state=args.random_state)
    print(f"baseline MAE: {validation.baseline_mae:.6f}")
    print(f"CV MAE: {validation.cv_mae:.6f}")

    model.fit(X, y)

    score_df = make_submission_base(sample, props_2016, props_2017)
    submission = create_submission(model, encoder, sample, score_df)

    timestamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    submission_path = args.output_dir / f"submission_{timestamp}.csv"
    metrics_path = args.output_dir / f"metrics_{timestamp}.json"

    submission.to_csv(submission_path, index=False)

    metrics = {
        "baseline_mae": validation.baseline_mae,
        "fold_mae": validation.fold_mae,
        "cv_mae": validation.cv_mae,
        "train_rows": int(len(train_df)),
        "feature_count": int(X.shape[1]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"submission written to: {submission_path}")
    print(f"metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
