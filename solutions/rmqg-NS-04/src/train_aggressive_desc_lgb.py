#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import re
import warnings
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr


def load_rows(path: Path):
    return list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))


def id_suffix(ids):
    return np.array([int(re.search(r"(\d+)$", mid).group(1)) for mid in ids], dtype=np.int64)


def metric(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    sp = float(spearmanr(y_true, y_pred).correlation)
    return rmse, sp


def simple_features(smiles_list):
    out = np.zeros((len(smiles_list), 4), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        out[i, 0] = len(s)
        out[i, 1] = s.count("=")
        out[i, 2] = s.count("#")
        out[i, 3] = s.count("(")
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)

    base = Path(__file__).resolve().parent
    train_rows = load_rows(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/train.csv")
    test_rows = load_rows(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/test.csv")

    train_ids = [r["id"] for r in train_rows]
    test_ids = [r["id"] for r in test_rows]
    y = np.array([float(r["target"]) for r in train_rows], dtype=np.float64)
    idx = id_suffix(train_ids)

    x_desc_tr = np.load(base / "features_rdkit/train_rdkit_desc_all.npy")
    x_desc_te = np.load(base / "features_rdkit/test_rdkit_desc_all.npy")
    x_tr = np.hstack([x_desc_tr, simple_features([r["smiles"] for r in train_rows])])
    x_te = np.hstack([x_desc_te, simple_features([r["smiles"] for r in test_rows])])

    oof = np.zeros(len(y), dtype=np.float64)
    pred_test = np.zeros(len(test_rows), dtype=np.float64)

    for fold in range(5):
        va = np.where(idx % 5 == fold)[0]
        tr = np.where(idx % 5 != fold)[0]
        model = lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.02,
            num_leaves=127,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.1,
            reg_lambda=2.0,
            objective="huber",
            alpha=0.9,
            random_state=2026 + fold,
            n_jobs=8,
            verbosity=-1,
        )
        model.fit(
            x_tr[tr],
            y[tr],
            eval_set=[(x_tr[va], y[va])],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        pva = model.predict(x_tr[va])
        pte = model.predict(x_te)
        oof[va] = pva
        pred_test += pte / 5.0

        rm, sp = metric(y[va], pva)
        print(f"fold={fold} rmse={rm:.5f} spearman={sp:.5f}", flush=True)

    rm, sp = metric(y, oof)
    print(f"OOF rmse={rm:.5f} spearman={sp:.5f}", flush=True)

    out_csv = base / "results_aggressive_desc_lgb.csv"
    out_zip = base / "NS-2026-04-answer-aggressive-desc-lgb.zip"

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prediction"])
        for mid, val in zip(test_ids, pred_test):
            if not math.isfinite(float(val)):
                raise ValueError(f"invalid prediction: {mid}={val}")
            w.writerow([mid, f"{float(val):.9f}"])

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname="results.csv")

    print(f"saved {out_csv}")
    print(f"saved {out_zip}")


if __name__ == "__main__":
    main()
