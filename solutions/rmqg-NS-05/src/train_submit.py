import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LABELS = [
    "footsteps",
    "keyboard",
    "door",
    "alarm",
    "vehicle",
    "rain",
    "applause",
    "glass_break",
    "ambient",
]
RARE_LABELS = {"door", "alarm", "vehicle", "glass_break"}
NON_AMBIENT = [x for x in LABELS if x != "ambient"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def multilabel_matrix(label_series):
    y = np.zeros((len(label_series), len(LABELS)), dtype=np.int8)
    pos = {label: i for i, label in enumerate(LABELS)}
    for row_idx, raw in enumerate(label_series):
        for label in str(raw).split("|"):
            y[row_idx, pos[label]] = 1
    return y


def load_frame(data_root: Path, split: str):
    meta = pd.read_csv(data_root / f"{split}.csv")
    feats = pd.read_csv(data_root / "features" / f"{split}_audio_features.csv")
    df = meta.merge(feats, on="id", how="left", suffixes=("", "_feat"))
    librosa_path = data_root / "features" / f"{split}_librosa_features.csv"
    if librosa_path.exists():
        librosa_feats = pd.read_csv(librosa_path)
        df = df.merge(librosa_feats, on="id", how="left")
    ast_path = data_root / "features" / f"{split}_ast_features.csv"
    if ast_path.exists():
        ast_feats = pd.read_csv(ast_path)
        df = df.merge(ast_feats, on="id", how="left")
    return df


def make_features(train_df, test_df):
    train_x = train_df.drop(columns=["labels", "audio"], errors="ignore").copy()
    test_x = test_df.drop(columns=["audio"], errors="ignore").copy()
    all_x = pd.concat([train_x, test_x], axis=0, ignore_index=True)
    ids = all_x.pop("id")
    _ = ids

    for col in ["site", "device"]:
        if col in all_x:
            all_x[col] = all_x[col].astype("category")
    all_x = pd.get_dummies(all_x, columns=[c for c in ["site", "device"] if c in all_x])
    all_x = all_x.fillna(all_x.median(numeric_only=True))
    x = all_x.astype(np.float32).to_numpy()
    return x[: len(train_df)], x[len(train_df) :]


def model_factories(seed):
    return [
        (
            "logreg",
            MultiOutputClassifier(
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=seed,
                    ),
                )
            ),
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=900,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed + 1,
                n_jobs=-1,
            ),
        ),
        (
            "lightgbm",
            MultiOutputClassifier(
                LGBMClassifier(
                    n_estimators=350,
                    learning_rate=0.025,
                    num_leaves=15,
                    max_depth=5,
                    min_child_samples=12,
                    subsample=0.85,
                    colsample_bytree=0.75,
                    reg_alpha=0.05,
                    reg_lambda=0.25,
                    class_weight="balanced",
                    random_state=seed + 3,
                    n_jobs=-1,
                    verbosity=-1,
                )
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=700,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed + 2,
                n_jobs=-1,
            ),
        ),
    ]


def predict_proba_matrix(model, x):
    if isinstance(model, MultiOutputClassifier):
        probs = [est.predict_proba(x)[:, 1] for est in model.estimators_]
        return np.vstack(probs).T
    probs = model.predict_proba(x)
    if isinstance(probs, list):
        return np.vstack([p[:, 1] for p in probs]).T
    return probs


def sample_f1(y_true, y_pred):
    scores = []
    for a, b in zip(y_true, y_pred):
        aa = set(np.where(a == 1)[0])
        bb = set(np.where(b == 1)[0])
        if not aa and not bb:
            scores.append(1.0)
        elif not aa or not bb:
            scores.append(0.0)
        else:
            scores.append(2 * len(aa & bb) / (len(aa) + len(bb)))
    return float(np.mean(scores))


def rare_recall(y_true, y_pred):
    idx = [LABELS.index(x) for x in RARE_LABELS]
    recalls = []
    for i in idx:
        denom = y_true[:, i].sum()
        recalls.append(0.0 if denom == 0 else ((y_true[:, i] == 1) & (y_pred[:, i] == 1)).sum() / denom)
    return float(np.mean(recalls))


def postprocess(probs, thresholds, min_labels=1, max_labels=3):
    pred = probs >= thresholds[None, :]
    ambient_idx = LABELS.index("ambient")
    non_ambient_idx = [LABELS.index(x) for x in NON_AMBIENT]

    for row_idx in range(len(pred)):
        row = pred[row_idx]
        if row[ambient_idx] and row[non_ambient_idx].any():
            row[ambient_idx] = False
        if not row.any():
            best = int(np.argmax(probs[row_idx]))
            row[best] = True
        if row[ambient_idx]:
            row[:] = False
            row[ambient_idx] = True
            continue
        active = np.where(row)[0]
        if len(active) > max_labels:
            keep = active[np.argsort(probs[row_idx, active])[-max_labels:]]
            row[:] = False
            row[keep] = True
        if min_labels > 1 and not row[ambient_idx] and row.sum() < min_labels:
            order = np.argsort(probs[row_idx, non_ambient_idx])[::-1]
            for j in order[: min_labels - int(row.sum())]:
                row[non_ambient_idx[j]] = True
    return pred.astype(np.int8)


def evaluate(y_true, y_pred):
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    samples = sample_f1(y_true, y_pred)
    rare = rare_recall(y_true, y_pred)
    return {"macro_f1": macro, "sample_f1": samples, "rare_recall": rare}


def search_thresholds(y_true, oof_probs):
    thresholds = np.full(len(LABELS), 0.45, dtype=np.float32)
    grid = np.arange(0.15, 0.86, 0.02)

    for label_idx in range(len(LABELS)):
        best_t = thresholds[label_idx]
        best_score = -1.0
        for t in grid:
            trial = thresholds.copy()
            trial[label_idx] = t
            pred = postprocess(oof_probs, trial)
            metrics = evaluate(y_true, pred)
            score = metrics["macro_f1"] + metrics["sample_f1"] + 1.2 * metrics["rare_recall"]
            if score > best_score:
                best_score = score
                best_t = t
        thresholds[label_idx] = best_t

    best = None
    for max_labels in [2, 3, 4]:
        pred = postprocess(oof_probs, thresholds, max_labels=max_labels)
        metrics = evaluate(y_true, pred)
        score = metrics["macro_f1"] + metrics["sample_f1"] + 1.2 * metrics["rare_recall"]
        if best is None or score > best[0]:
            best = (score, max_labels, metrics)
    return thresholds, best[1], best[2]


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    train_df = load_frame(data_root, "train")
    test_df = load_frame(data_root, "test")
    x_train, x_test = make_features(train_df, test_df)
    y = multilabel_matrix(train_df["labels"])

    strat = train_df["labels"].astype(str)
    if strat.value_counts().min() >= args.folds:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = splitter.split(x_train, strat)
    else:
        splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = splitter.split(x_train)

    oof = np.zeros((len(train_df), len(LABELS)), dtype=np.float32)
    test_probs = np.zeros((len(test_df), len(LABELS)), dtype=np.float32)
    factories = model_factories(args.seed)

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        fold_probs = np.zeros((len(va_idx), len(LABELS)), dtype=np.float32)
        fold_test = np.zeros((len(test_df), len(LABELS)), dtype=np.float32)
        for name, model in factories:
            model.fit(x_train[tr_idx], y[tr_idx])
            fold_probs += predict_proba_matrix(model, x_train[va_idx]) / len(factories)
            fold_test += predict_proba_matrix(model, x_test) / len(factories)
        oof[va_idx] = fold_probs
        test_probs += fold_test / args.folds
        print(f"fold {fold} done")

    thresholds, max_labels, cv_metrics = search_thresholds(y, oof)
    pred_oof = postprocess(oof, thresholds, max_labels=max_labels)
    print("cv", json.dumps(evaluate(y, pred_oof), ensure_ascii=False, indent=2))
    print(classification_report(y, pred_oof, target_names=LABELS, zero_division=0, digits=3))
    print("thresholds", dict(zip(LABELS, np.round(thresholds, 3).tolist())))
    print("max_labels", max_labels)

    final_pred = postprocess(test_probs, thresholds, max_labels=max_labels)
    rows = []
    for sid, row in zip(test_df["id"], final_pred):
        labels = [LABELS[i] for i in np.where(row == 1)[0]]
        if "ambient" in labels and len(labels) > 1:
            labels = ["ambient"]
        rows.append({"id": sid, "labels": "|".join(labels)})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
