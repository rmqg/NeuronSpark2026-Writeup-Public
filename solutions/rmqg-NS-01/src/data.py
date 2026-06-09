"""Data loading, feature engineering, and B1 baseline for NS-2026-01."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "agent" / "out"
SUB_DIR = ROOT / "submissions"

SEED = 42
MAE_REF = 1000.0
RMSE_REF = 1500.0
MAPE_REF = 0.50

CATEGORICAL = ["meal", "canteen_area", "weather", "menu_type"]
CAT_VALUES = {
    "meal": ["breakfast", "lunch", "dinner"],
    "canteen_area": ["A01", "A02", "A03", "A04", "A05", "A06"],
    "weather": ["clear", "cloudy", "rain"],
    "menu_type": ["light", "noodle", "porridge", "rice_set", "special", "spicy", "western"],
}
CAT_DTYPES = {c: pd.CategoricalDtype(categories=v) for c, v in CAT_VALUES.items()}
FEATURES = [
    "meal", "canteen_area",
    "weekday", "is_weekend", "semester_week",
    "is_holiday", "is_exam_week", "is_makeup_day", "campus_event_level",
    "weather", "temperature", "feels_like", "humidity", "wind_speed", "rain_level",
    "demand_index",
    "menu_type", "menu_popularity", "is_promotion",
    "days_since_start",
    "area_meal_global_mean",
    "area_meal_exam_mean", "area_meal_holiday_mean",
]


@dataclass
class Tables:
    train: pd.DataFrame
    test: pd.DataFrame
    calendar: pd.DataFrame
    weather: pd.DataFrame
    menu: pd.DataFrame


def load_all() -> Tables:
    return Tables(
        train=pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"]),
        test=pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"]),
        calendar=pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"]),
        weather=pd.read_csv(DATA_DIR / "weather.csv", parse_dates=["date"]),
        menu=pd.read_csv(DATA_DIR / "menu.csv", parse_dates=["date"]),
    )


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return MAE/RMSE/MAPE and the official 500-point breakdown."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)))
    mae_s = 200.0 * max(0.0, 1.0 - mae / MAE_REF)
    rmse_s = 150.0 * max(0.0, 1.0 - rmse / RMSE_REF)
    mape_s = 150.0 * max(0.0, 1.0 - mape / MAPE_REF)
    return {
        "mae": mae, "rmse": rmse, "mape": mape,
        "mae_score": mae_s, "rmse_score": rmse_s, "mape_score": mape_s,
        "total": mae_s + rmse_s + mape_s,
    }


def build_features(keys_df: pd.DataFrame, train_df: pd.DataFrame, tables: Tables) -> pd.DataFrame:
    """Join calendar/weather/menu onto (date, meal, canteen_area) keys.

    `train_df` is the fold-internal training data used to compute the
    one historical aggregate feature (area_meal_global_mean).
    """
    df = keys_df.merge(tables.calendar, on="date", how="left")
    df = df.merge(tables.weather, on=["date", "meal"], how="left")
    df = df.merge(tables.menu, on=["date", "meal", "canteen_area"], how="left")

    start = tables.calendar["date"].min()
    df["days_since_start"] = (df["date"] - start).dt.days

    area_meal_mean = (
        train_df.groupby(["meal", "canteen_area"])["volume"].mean()
        .rename("area_meal_global_mean").reset_index()
    )
    df = df.merge(area_meal_mean, on=["meal", "canteen_area"], how="left")

    train_joined = train_df.merge(
        tables.calendar[["date", "is_exam_week", "is_holiday"]], on="date", how="left"
    )
    area_meal_exam = (
        train_joined[train_joined["is_exam_week"] == 1]
        .groupby(["meal", "canteen_area"])["volume"].mean()
        .rename("area_meal_exam_mean").reset_index()
    )
    area_meal_hol = (
        train_joined[train_joined["is_holiday"] == 1]
        .groupby(["meal", "canteen_area"])["volume"].mean()
        .rename("area_meal_holiday_mean").reset_index()
    )
    df = df.merge(area_meal_exam, on=["meal", "canteen_area"], how="left")
    df = df.merge(area_meal_hol, on=["meal", "canteen_area"], how="left")

    for c, dt in CAT_DTYPES.items():
        df[c] = df[c].astype(dt)
    return df


def baseline_b1(train_df: pd.DataFrame, target_df: pd.DataFrame, tables: Tables) -> np.ndarray:
    """Predict by (meal, area, weekday) mean; override holidays by (meal, area, is_holiday=1) mean."""
    train_joined = train_df.merge(tables.calendar[["date", "weekday", "is_holiday"]], on="date", how="left")
    target_joined = target_df.merge(tables.calendar[["date", "weekday", "is_holiday"]], on="date", how="left")

    wd_mean = train_joined.groupby(["meal", "canteen_area", "weekday"])["volume"].mean()
    hol_mean = (
        train_joined[train_joined["is_holiday"] == 1]
        .groupby(["meal", "canteen_area"])["volume"].mean()
    )

    keys_wd = list(zip(target_joined["meal"], target_joined["canteen_area"], target_joined["weekday"]))
    keys_ma = list(zip(target_joined["meal"], target_joined["canteen_area"]))
    pred = np.array([wd_mean[k] for k in keys_wd], dtype=float)
    mask = target_joined["is_holiday"].to_numpy() == 1
    pred[mask] = np.array([hol_mean[k] for k, m in zip(keys_ma, mask) if m])
    return pred


def time_split(train_df: pd.DataFrame, val_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train into earlier vs last `val_days` of unique dates, preserving order."""
    cutoff = train_df["date"].sort_values().unique()[-val_days]
    fold_train = train_df[train_df["date"] < cutoff].copy()
    fold_val = train_df[train_df["date"] >= cutoff].copy()
    return fold_train, fold_val


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_all()
    fold_train, fold_val = time_split(tables.train, val_days=90)

    print(f"fold_train: {fold_train['date'].min().date()} -> {fold_train['date'].max().date()}, rows={len(fold_train)}")
    print(f"fold_val:   {fold_val['date'].min().date()} -> {fold_val['date'].max().date()}, rows={len(fold_val)}")

    pred = baseline_b1(fold_train, fold_val.drop(columns=["volume"]), tables)
    s = score(fold_val["volume"].to_numpy(), pred)
    line = (
        f"[B1] mae={s['mae']:.2f} rmse={s['rmse']:.2f} mape={s['mape']:.4f} "
        f"| scores mae={s['mae_score']:.1f} rmse={s['rmse_score']:.1f} mape={s['mape_score']:.1f} "
        f"total={s['total']:.1f}/500"
    )
    print(line)
    (OUT_DIR / "baseline_b1.txt").write_text(line + "\n", encoding="utf-8")

    feats = build_features(fold_val.drop(columns=["volume"]), fold_train, tables)
    print(f"\nfeature columns ({len(FEATURES)}): {FEATURES}")
    print(f"feature df shape: {feats.shape}, dtypes sample:")
    print(feats[FEATURES].dtypes)
    print("\nsample row (first val record):")
    print(feats.iloc[0][["date"] + FEATURES].to_string())
