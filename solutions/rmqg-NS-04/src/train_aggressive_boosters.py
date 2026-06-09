#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import Descriptors
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import spearmanr


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    params: Dict[str, object]


def read_train(train_csv: Path) -> tuple[list[str], list[str], np.ndarray]:
    rows = list(csv.DictReader(train_csv.open("r", encoding="utf-8-sig", newline="")))
    ids = [r["id"] for r in rows]
    smiles = [r["smiles"] for r in rows]
    y = np.array([float(r["target"]) for r in rows], dtype=np.float64)
    return ids, smiles, y


def read_test(test_csv: Path) -> tuple[list[str], list[str]]:
    rows = list(csv.DictReader(test_csv.open("r", encoding="utf-8-sig", newline="")))
    return [r["id"] for r in rows], [r["smiles"] for r in rows]


def id_suffix(ids: Sequence[str]) -> np.ndarray:
    return np.array([int(re.search(r"(\d+)$", mid).group(1)) for mid in ids], dtype=np.int64)


def metric_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    sp = float(spearmanr(y_true, y_pred).correlation)
    return rmse, sp


def compute_rdkit_desc(smiles: Sequence[str], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.ndim == 2 and np.isfinite(arr).all():
            return arr.astype(np.float32)

    desc_funcs = [(name, func) for name, func in Descriptors._descList]
    out = np.zeros((len(smiles), len(desc_funcs)), dtype=np.float64)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        vals = []
        for _, fn in desc_funcs:
            try:
                v = float(fn(mol))
            except Exception:
                v = 0.0
            if not np.isfinite(v):
                v = 0.0
            if v > 1e6:
                v = 1e6
            elif v < -1e6:
                v = -1e6
            vals.append(v)
        out[i] = np.asarray(vals, dtype=np.float64)

    # robust winsorization and scaling
    p01 = np.percentile(out, 1.0, axis=0)
    p99 = np.percentile(out, 99.0, axis=0)
    out = np.clip(out, p01, p99)
    col_std = np.std(out, axis=0)
    col_std[col_std < 1e-6] = 1.0
    out = np.clip(out / col_std, -20.0, 20.0).astype(np.float32)
    np.save(cache_path, out)
    return out


def build_feature_matrix(base: Path, train_smiles: Sequence[str], test_smiles: Sequence[str]) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    x_parts_train: List[sparse.csr_matrix] = []
    x_parts_test: List[sparse.csr_matrix] = []

    # public hashed
    x_parts_train.append(sparse.load_npz(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_train.npz").tocsr())
    x_parts_test.append(sparse.load_npz(base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_test.npz").tocsr())

    # extra hashed spaces
    extras = [
        "nf4096_seed202604",
        "nf4096_seed202701",
        "nf8192_seed202604",
        "nf8192_seed202701",
        "nf16384_seed202604",
        "nf16384_seed202701",
    ]
    for tag in extras:
        tr = base / f"features_extra/hashed_train_{tag}.npz"
        te = base / f"features_extra/hashed_test_{tag}.npz"
        if tr.exists() and te.exists():
            x_parts_train.append(sparse.load_npz(tr).tocsr())
            x_parts_test.append(sparse.load_npz(te).tocsr())

    # morgan + rdkit 12
    x_parts_train.append(sparse.load_npz(base / "features_rdkit/train_morgan_r2_b2048.npz").tocsr())
    x_parts_test.append(sparse.load_npz(base / "features_rdkit/test_morgan_r2_b2048.npz").tocsr())
    tr_desc12 = base / "features_rdkit/train_rdkit_desc12.npz"
    te_desc12 = base / "features_rdkit/test_rdkit_desc12.npz"
    if tr_desc12.exists() and te_desc12.exists():
        x_parts_train.append(sparse.load_npz(tr_desc12).tocsr())
        x_parts_test.append(sparse.load_npz(te_desc12).tocsr())

    # full rdkit descriptors
    cache_train = base / "features_rdkit/train_rdkit_desc_all.npy"
    cache_test = base / "features_rdkit/test_rdkit_desc_all.npy"
    dtrain = compute_rdkit_desc(train_smiles, cache_train)
    dtest = compute_rdkit_desc(test_smiles, cache_test)
    x_parts_train.append(sparse.csr_matrix(dtrain, dtype=np.float32))
    x_parts_test.append(sparse.csr_matrix(dtest, dtype=np.float32))

    x_train = sparse.hstack(x_parts_train, format="csr", dtype=np.float32)
    x_test = sparse.hstack(x_parts_test, format="csr", dtype=np.float32)
    return x_train, x_test


def fit_model(spec: ModelSpec, x_tr: sparse.csr_matrix, y_tr: np.ndarray, x_va: sparse.csr_matrix, y_va: np.ndarray) -> np.ndarray:
    if spec.family == "xgb":
        model = xgb.XGBRegressor(**spec.params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            verbose=False,
        )
        return model.predict(x_va)

    if spec.family == "lgb":
        model = lgb.LGBMRegressor(**spec.params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(stopping_rounds=120, verbose=False)],
        )
        return model.predict(x_va)

    raise ValueError(f"Unknown family: {spec.family}")


def fit_model_predict_test(
    spec: ModelSpec,
    x_tr: sparse.csr_matrix,
    y_tr: np.ndarray,
    x_va: sparse.csr_matrix,
    y_va: np.ndarray,
    x_test: sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    if spec.family == "xgb":
        model = xgb.XGBRegressor(**spec.params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            verbose=False,
        )
        return model.predict(x_va), model.predict(x_test)

    if spec.family == "lgb":
        model = lgb.LGBMRegressor(**spec.params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(stopping_rounds=120, verbose=False)],
        )
        return model.predict(x_va), model.predict(x_test)

    raise ValueError(f"Unknown family: {spec.family}")


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    base = Path(__file__).resolve().parent
    train_csv = base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/train.csv"
    test_csv = base / "2a9fa6fc-563a-43b9-b8bb-1301289bb22d/test.csv"

    train_ids, train_smiles, y = read_train(train_csv)
    test_ids, test_smiles = read_test(test_csv)
    idx_num = id_suffix(train_ids)

    print("building feature matrix ...", flush=True)
    x_train, x_test = build_feature_matrix(base, train_smiles, test_smiles)
    print(f"x_train={x_train.shape} nnz={x_train.nnz}", flush=True)
    print(f"x_test={x_test.shape} nnz={x_test.nnz}", flush=True)

    specs = [
        ModelSpec(
            name="xgb_d6_lr003",
            family="xgb",
            params={
                "n_estimators": 3200,
                "learning_rate": 0.03,
                "max_depth": 6,
                "min_child_weight": 8,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.0,
                "reg_lambda": 2.0,
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "n_jobs": 8,
                "random_state": 2026,
                "early_stopping_rounds": 180,
            },
        ),
        ModelSpec(
            name="xgb_d8_lr002",
            family="xgb",
            params={
                "n_estimators": 4200,
                "learning_rate": 0.02,
                "max_depth": 8,
                "min_child_weight": 12,
                "subsample": 0.85,
                "colsample_bytree": 0.70,
                "reg_alpha": 0.5,
                "reg_lambda": 3.0,
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "n_jobs": 8,
                "random_state": 2027,
                "early_stopping_rounds": 220,
            },
        ),
        ModelSpec(
            name="lgb_l2_a",
            family="lgb",
            params={
                "n_estimators": 5000,
                "learning_rate": 0.02,
                "num_leaves": 127,
                "max_depth": -1,
                "min_child_samples": 24,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.0,
                "reg_lambda": 2.0,
                "objective": "regression",
                "n_jobs": 8,
                "random_state": 2028,
                "verbosity": -1,
            },
        ),
        ModelSpec(
            name="lgb_huber_b",
            family="lgb",
            params={
                "n_estimators": 5000,
                "learning_rate": 0.02,
                "num_leaves": 191,
                "max_depth": -1,
                "min_child_samples": 20,
                "subsample": 0.90,
                "colsample_bytree": 0.70,
                "reg_alpha": 0.2,
                "reg_lambda": 2.0,
                "objective": "huber",
                "alpha": 0.9,
                "n_jobs": 8,
                "random_state": 2029,
                "verbosity": -1,
            },
        ),
    ]

    # 5-fold by id % 5
    folds = [np.where(idx_num % 5 == k)[0] for k in range(5)]

    oof_matrix = np.zeros((len(train_ids), len(specs)), dtype=np.float64)
    test_matrix = np.zeros((len(test_ids), len(specs)), dtype=np.float64)

    for m_idx, spec in enumerate(specs):
        print(f"\\nmodel={spec.name}", flush=True)
        fold_preds_test = []
        for k in range(5):
            va = folds[k]
            tr = np.hstack([folds[j] for j in range(5) if j != k])
            pred_va, pred_te = fit_model_predict_test(
                spec,
                x_train[tr],
                y[tr],
                x_train[va],
                y[va],
                x_test,
            )
            oof_matrix[va, m_idx] = pred_va
            fold_preds_test.append(pred_te)
            fr, fs = metric_pair(y[va], pred_va)
            print(f"  fold={k} rmse={fr:.5f} spearman={fs:.5f}", flush=True)

        test_matrix[:, m_idx] = np.mean(np.vstack(fold_preds_test), axis=0)
        mr, ms = metric_pair(y, oof_matrix[:, m_idx])
        print(f"  OOF {spec.name} rmse={mr:.5f} spearman={ms:.5f}", flush=True)

    # blend by optimizing OOF objective
    def objective(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w)
        w /= w.sum() + 1e-12
        pred = oof_matrix @ w
        rmse, sp = metric_pair(y, pred)
        uniform = np.full_like(w, 1.0 / len(w))
        reg = float(np.sum((w - uniform) ** 2))
        return rmse - 0.48 * sp + 0.01 * reg

    res = minimize(objective, np.zeros(len(specs), dtype=np.float64), method="L-BFGS-B")
    w = np.exp(res.x)
    w /= w.sum() + 1e-12

    blend_oof = oof_matrix @ w
    blend_rmse, blend_sp = metric_pair(y, blend_oof)
    print("\\nblend weights:")
    for spec, wi in sorted(zip(specs, w), key=lambda x: -x[1]):
        print(f"  {spec.name:16s} {wi:.6f}")
    print(f"blend OOF rmse={blend_rmse:.5f} spearman={blend_sp:.5f}", flush=True)

    pred_test = test_matrix @ w

    out_csv = base / "results_aggressive_boosters.csv"
    out_zip = base / "NS-2026-04-answer-aggressive-booster.zip"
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
