#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import spearmanr


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    params: Dict[str, object]


def read_train(train_csv: Path):
    rows = list(csv.DictReader(train_csv.open("r", encoding="utf-8-sig", newline="")))
    ids = [r["id"] for r in rows]
    y = np.array([float(r["target"]) for r in rows], dtype=np.float64)
    return ids, y


def read_test(test_csv: Path):
    rows = list(csv.DictReader(test_csv.open("r", encoding="utf-8-sig", newline="")))
    return [r["id"] for r in rows]


def id_suffix(ids: Sequence[str]) -> np.ndarray:
    return np.array([int(re.search(r"(\d+)$", mid).group(1)) for mid in ids], dtype=np.int64)


def metric(y_true: np.ndarray, y_pred: np.ndarray):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    sp = float(spearmanr(y_true, y_pred).correlation)
    return rmse, sp


def load_features(base: Path):
    parts_tr = []
    parts_te = []
    core = [
        ("2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_train.npz", "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_test.npz"),
        ("features_extra/hashed_train_nf4096_seed202604.npz", "features_extra/hashed_test_nf4096_seed202604.npz"),
        ("features_extra/hashed_train_nf8192_seed202604.npz", "features_extra/hashed_test_nf8192_seed202604.npz"),
        ("features_extra/hashed_train_nf8192_seed202701.npz", "features_extra/hashed_test_nf8192_seed202701.npz"),
        ("features_extra/hashed_train_nf16384_seed202604.npz", "features_extra/hashed_test_nf16384_seed202604.npz"),
        ("features_extra/hashed_train_nf16384_seed202701.npz", "features_extra/hashed_test_nf16384_seed202701.npz"),
        ("features_rdkit/train_morgan_r2_b2048.npz", "features_rdkit/test_morgan_r2_b2048.npz"),
    ]
    for tr, te in core:
        parts_tr.append(sparse.load_npz(base / tr).tocsr())
        parts_te.append(sparse.load_npz(base / te).tocsr())

    # optional cached rdkit all descriptors
    tr_all = base / "features_rdkit/train_rdkit_desc_all.npy"
    te_all = base / "features_rdkit/test_rdkit_desc_all.npy"
    if tr_all.exists() and te_all.exists():
        dtr = np.load(tr_all)
        dte = np.load(te_all)
        if dtr.ndim == 2 and dte.ndim == 2 and np.isfinite(dtr).all() and np.isfinite(dte).all():
            parts_tr.append(sparse.csr_matrix(dtr.astype(np.float32)))
            parts_te.append(sparse.csr_matrix(dte.astype(np.float32)))

    xtr = sparse.hstack(parts_tr, format="csr", dtype=np.float32)
    xte = sparse.hstack(parts_te, format="csr", dtype=np.float32)
    return xtr, xte


def fit_predict(spec: ModelSpec, xtr, ytr, xva, yva, xte):
    if spec.family == "xgb":
        m = xgb.XGBRegressor(**spec.params)
        m.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
        return m.predict(xva), m.predict(xte)
    if spec.family == "lgb":
        m = lgb.LGBMRegressor(**spec.params)
        m.fit(
            xtr,
            ytr,
            eval_set=[(xva, yva)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        return m.predict(xva), m.predict(xte)
    raise ValueError(spec.family)


def main():
    base = Path(__file__).resolve().parent
    train_ids, y = read_train(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/train.csv")
    test_ids = read_test(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/test.csv")
    idx = id_suffix(train_ids)

    print("load features ...", flush=True)
    x_train, x_test = load_features(base)
    print(f"x_train={x_train.shape} nnz={x_train.nnz}", flush=True)

    specs = [
        ModelSpec(
            name="xgb_fast",
            family="xgb",
            params={
                "n_estimators": 1400,
                "learning_rate": 0.03,
                "max_depth": 7,
                "min_child_weight": 8,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.1,
                "reg_lambda": 2.5,
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "n_jobs": 8,
                "random_state": 2040,
                "early_stopping_rounds": 120,
            },
        ),
        ModelSpec(
            name="lgb_fast",
            family="lgb",
            params={
                "n_estimators": 2400,
                "learning_rate": 0.03,
                "num_leaves": 127,
                "max_depth": -1,
                "min_child_samples": 20,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.1,
                "reg_lambda": 2.0,
                "objective": "regression",
                "n_jobs": 8,
                "random_state": 2041,
                "verbosity": -1,
            },
        ),
    ]

    folds = [np.where(idx % 3 == k)[0] for k in range(3)]
    oof = np.zeros((len(y), len(specs)), dtype=np.float64)
    ptest = np.zeros((len(test_ids), len(specs)), dtype=np.float64)

    for m_i, spec in enumerate(specs):
        print(f"\\nmodel={spec.name}", flush=True)
        fold_test = []
        for k in range(3):
            va = folds[k]
            tr = np.hstack([folds[j] for j in range(3) if j != k])
            pva, pte = fit_predict(spec, x_train[tr], y[tr], x_train[va], y[va], x_test)
            oof[va, m_i] = pva
            fold_test.append(pte)
            fr, fs = metric(y[va], pva)
            print(f"  fold={k} rmse={fr:.5f} spearman={fs:.5f}", flush=True)
        ptest[:, m_i] = np.mean(np.vstack(fold_test), axis=0)
        mr, ms = metric(y, oof[:, m_i])
        print(f"  OOF rmse={mr:.5f} spearman={ms:.5f}", flush=True)

    def obj(raw):
        w = np.exp(raw)
        w /= w.sum() + 1e-12
        pred = oof @ w
        rm, sp = metric(y, pred)
        return rm - 0.48 * sp

    res = minimize(obj, np.zeros(len(specs)), method="L-BFGS-B")
    w = np.exp(res.x)
    w /= w.sum() + 1e-12
    pred_test = ptest @ w
    rm, sp = metric(y, oof @ w)
    print(f"\\nblend weights: {w}")
    print(f"blend OOF rmse={rm:.5f} spearman={sp:.5f}")

    out_csv = base / "results_aggressive_fast.csv"
    out_zip = base / "NS-2026-04-answer-aggressive-fast.zip"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["id", "prediction"])
        for mid, val in zip(test_ids, pred_test):
            if not math.isfinite(float(val)):
                raise ValueError(f"invalid prediction: {mid}={val}")
            wcsv.writerow([mid, f"{float(val):.9f}"])
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname="results.csv")
    print(f"saved {out_csv}")
    print(f"saved {out_zip}")


if __name__ == "__main__":
    main()
