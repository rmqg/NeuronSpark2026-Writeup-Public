"""Train LightGBM, predict, and verify the NS-2026-01 submission."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import (
    CATEGORICAL, DATA_DIR, FEATURES, OUT_DIR, SEED, SUB_DIR,
    Tables, baseline_b1, build_features, load_all, score, time_split,
)


LGB_PARAMS = dict(
    objective="regression_l1",
    metric="mae",
    num_leaves=63,
    learning_rate=0.05,
    n_estimators=6000,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=0.1,
    random_state=SEED,
    verbosity=-1,
)
MODEL_PATH = SUB_DIR / "model.txt"
RESULTS_PATH = SUB_DIR / "results.csv"
ZIP_PATH = SUB_DIR / "NS-2026-01-answer.zip"


def train(tables: Tables) -> int:
    """Train on 470/90 split, return best_iter for full-data refit in predict()."""
    fold_train, fold_val = time_split(tables.train, val_days=90)
    X_train = build_features(fold_train[["date", "meal", "canteen_area"]], fold_train, tables)[FEATURES]
    y_train = fold_train["volume"].to_numpy()
    X_val = build_features(fold_val[["date", "meal", "canteen_area"]], fold_train, tables)[FEATURES]
    y_val = fold_val["volume"].to_numpy()

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_names=["val"],
        categorical_feature=CATEGORICAL,
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )
    best_iter = model.best_iteration_ or LGB_PARAMS["n_estimators"]

    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    s_tr = score(y_train, pred_train)
    s_va = score(y_val, pred_val)
    b1_val = baseline_b1(fold_train, fold_val.drop(columns=["volume"]), tables)
    s_b1 = score(y_val, b1_val)

    print(f"\n[train] mae={s_tr['mae']:.2f} rmse={s_tr['rmse']:.2f} mape={s_tr['mape']:.4f} score={s_tr['total']:.1f}")
    print(f"[val ]  mae={s_va['mae']:.2f} rmse={s_va['rmse']:.2f} mape={s_va['mape']:.4f} score={s_va['total']:.1f}")
    print(f"[B1  ]  mae={s_b1['mae']:.2f} rmse={s_b1['rmse']:.2f} mape={s_b1['mape']:.4f} score={s_b1['total']:.1f}")
    print(f"[lift] LightGBM vs B1: +{s_va['total'] - s_b1['total']:.1f} pts ({(s_va['total']/s_b1['total']-1)*100:+.1f}%)")
    print(f"[best_iter] {best_iter}")

    imp = pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    print(f"\nTop 10 features:\n{imp.head(10).to_string(index=False)}")

    val_out = fold_val[["date", "meal", "canteen_area"]].copy()
    val_out["y_true"] = y_val
    val_out["y_pred"] = pred_val
    val_out.to_csv(OUT_DIR / "val_preds.csv", index=False)
    summary = (
        f"train: mae={s_tr['mae']:.2f} score={s_tr['total']:.1f}/500\n"
        f"val:   mae={s_va['mae']:.2f} score={s_va['total']:.1f}/500\n"
        f"B1:    mae={s_b1['mae']:.2f} score={s_b1['total']:.1f}/500\n"
        f"lift:  +{s_va['total'] - s_b1['total']:.1f} pts vs B1\n"
        f"best_iter: {best_iter}\n"
    )
    (OUT_DIR / "val_scores.txt").write_text(summary, encoding="utf-8")
    (OUT_DIR / "best_iter.txt").write_text(str(best_iter), encoding="utf-8")
    return best_iter


def predict(tables: Tables) -> None:
    """Refit on full 560 days with best_iter (no early stopping), predict test."""
    best_iter = int((OUT_DIR / "best_iter.txt").read_text().strip())
    full_X = build_features(tables.train[["date", "meal", "canteen_area"]], tables.train, tables)[FEATURES]
    full_y = tables.train["volume"].to_numpy()

    params = dict(LGB_PARAMS)
    params["n_estimators"] = best_iter
    model = lgb.LGBMRegressor(**params)
    model.fit(full_X, full_y, categorical_feature=CATEGORICAL)
    model.booster_.save_model(str(MODEL_PATH))
    print(f"refit on full {len(tables.train)} rows with n_estimators={best_iter}")

    X_test = build_features(tables.test, tables.train, tables)[FEATURES]
    pred = np.clip(model.predict(X_test), 0.0, None)
    out = tables.test.copy()
    out["volume"] = pred
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out[["date", "meal", "canteen_area", "volume"]].to_csv(RESULTS_PATH, index=False)
    print(f"wrote {RESULTS_PATH}  rows={len(out)}  volume[min,max,mean]=[{pred.min():.1f}, {pred.max():.1f}, {pred.mean():.1f}]")


def _plot_curves() -> None:
    df = pd.read_csv(OUT_DIR / "val_preds.csv", parse_dates=["date"])
    areas = sorted(df["canteen_area"].unique())
    fig, axes = plt.subplots(len(areas), 1, figsize=(14, 2.2 * len(areas)), sharex=True)
    for ax, area in zip(axes, areas):
        sub = df[df["canteen_area"] == area].groupby("date")[["y_true", "y_pred"]].sum()
        ax.plot(sub.index, sub["y_true"], label="actual", linewidth=1.0)
        ax.plot(sub.index, sub["y_pred"], label="pred", linewidth=1.0, alpha=0.8)
        ax.set_ylabel(area)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("date")
    fig.suptitle("Validation: daily volume sum per area (actual vs predicted)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "curve_by_area.png", dpi=120)
    plt.close(fig)


def _plot_residuals(tables: Tables) -> None:
    df = pd.read_csv(OUT_DIR / "val_preds.csv", parse_dates=["date"])
    df = df.merge(tables.calendar[["date", "weekday", "is_holiday"]], on="date", how="left")
    df["resid"] = df["y_true"] - df["y_pred"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for wd in sorted(df["weekday"].unique()):
        axes[0].hist(df[df["weekday"] == wd]["resid"], bins=30, alpha=0.4, label=f"wd={wd}")
    axes[0].set_title("Residual by weekday"); axes[0].set_xlabel("residual"); axes[0].legend(fontsize=8)
    for h in [0, 1]:
        axes[1].hist(df[df["is_holiday"] == h]["resid"], bins=30, alpha=0.5, label=f"holiday={h}")
    axes[1].set_title("Residual by is_holiday"); axes[1].set_xlabel("residual"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "residuals.png", dpi=120)
    plt.close(fig)


def verify(tables: Tables) -> None:
    _plot_curves()
    _plot_residuals(tables)

    digest = hashlib.sha256(RESULTS_PATH.read_bytes()).hexdigest()
    (OUT_DIR / "submission.sha256").write_text(f"{digest}  results.csv\n", encoding="utf-8")
    print(f"sha256: {digest}")

    subprocess.run(
        [sys.executable, str(DATA_DIR / "tools" / "check_format.py"),
         str(RESULTS_PATH), "--test-csv", str(DATA_DIR / "test.csv")],
        check=True,
    )

    ZIP_PATH.unlink(missing_ok=True)
    subprocess.run(["zip", "-j", str(ZIP_PATH), str(RESULTS_PATH)], check=True, cwd=SUB_DIR)
    listing = subprocess.run(["unzip", "-l", str(ZIP_PATH)], capture_output=True, text=True, check=True).stdout
    print(listing)
    print(f"verified -> {ZIP_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "predict", "verify", "all"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_all()

    if args.mode in ("train", "all"):
        train(tables)
    if args.mode in ("predict", "all"):
        predict(tables)
    if args.mode in ("verify", "all"):
        verify(tables)


if __name__ == "__main__":
    main()
