#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PRIORITY_LABELS = {"computer_hardware", "medical_health", "space_science"}
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUT_PATH = PACKAGE_ROOT / "submission" / "results.csv"


@dataclass
class FittedBaseline:
    labels: list[str]
    models: list[object]
    class_multipliers: np.ndarray


def load_label_map(data_dir: Path) -> list[str]:
    with open(data_dir / "label_map.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    labels = data.get("labels", data)
    if isinstance(labels, dict):
        return list(labels.keys())
    return [str(item["name"] if isinstance(item, dict) else item) for item in labels]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("f")]


def score_like(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> tuple[float, float, float]:
    macro = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    priority_mask = np.isin(y_true, list(PRIORITY_LABELS))
    if priority_mask.sum() == 0:
        priority_recall = 1.0
    else:
        priority_recall = float((y_true[priority_mask] == y_pred[priority_mask]).sum() / priority_mask.sum())
    score = 900.0 * macro + 200.0 * priority_recall + 100.0
    return macro, priority_recall, score


def confidence_weights(confidence: pd.Series, min_weight: float, max_weight: float) -> np.ndarray:
    values = confidence.astype(float).to_numpy()
    lo, hi = np.quantile(values, [0.05, 0.95])
    scaled = (values - lo) / max(hi - lo, 1e-12)
    return min_weight + (max_weight - min_weight) * np.clip(scaled, 0.0, 1.0)


def make_linear_model(seed: int, c_value: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=2500,
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_tree_model(
    seed: int,
    n_estimators: int,
    min_samples_leaf: int,
    max_features: str | None,
    n_jobs: int,
) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
        n_jobs=n_jobs,
    )


def fit_with_weights(model: object, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> object:
    if isinstance(model, Pipeline):
        model.fit(x, y, clf__sample_weight=weights)
    else:
        model.fit(x, y, sample_weight=weights)
    return model


def model_classes(model: object) -> np.ndarray:
    if isinstance(model, Pipeline):
        return model.named_steps["clf"].classes_
    return model.classes_


def aligned_proba(model: object, x: np.ndarray, labels: list[str]) -> np.ndarray:
    raw = model.predict_proba(x)
    classes = list(model_classes(model))
    out = np.zeros((len(x), len(labels)), dtype=np.float64)
    for model_idx, label in enumerate(classes):
        if label in labels:
            out[:, labels.index(label)] = raw[:, model_idx]
    row_sum = out.sum(axis=1, keepdims=True)
    return out / np.maximum(row_sum, 1e-12)


def ensemble_proba(models: list[object], x: np.ndarray, labels: list[str]) -> np.ndarray:
    probs = [aligned_proba(model, x, labels) for model in models]
    return np.mean(probs, axis=0)


def predict_from_proba(proba: np.ndarray, labels: list[str], multipliers: np.ndarray) -> np.ndarray:
    adjusted = proba * multipliers.reshape(1, -1)
    return np.array([labels[idx] for idx in adjusted.argmax(axis=1)])


def search_class_multipliers(
    proba: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    grid: np.ndarray,
    rounds: int,
) -> np.ndarray:
    multipliers = np.ones(len(labels), dtype=np.float64)
    best_pred = predict_from_proba(proba, labels, multipliers)
    _, _, best_score = score_like(y_true, best_pred, labels)

    for _ in range(rounds):
        improved = False
        for class_idx in range(len(labels)):
            original = multipliers[class_idx]
            best_value = original
            for value in grid:
                trial = multipliers.copy()
                trial[class_idx] = value
                pred = predict_from_proba(proba, labels, trial)
                _, _, trial_score = score_like(y_true, pred, labels)
                if trial_score > best_score:
                    best_score = trial_score
                    best_value = value
                    improved = True
            multipliers[class_idx] = best_value
        if not improved:
            break
    return multipliers


def parse_float_list(raw: str, arg_name: str) -> np.ndarray:
    try:
        values = np.array([float(item.strip()) for item in raw.split(",") if item.strip()], dtype=np.float64)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{arg_name} must be a comma-separated float list") from exc
    if len(values) == 0:
        raise argparse.ArgumentTypeError(f"{arg_name} must contain at least one value")
    if np.any(values <= 0):
        raise argparse.ArgumentTypeError(f"{arg_name} values must be positive")
    return values


def parse_tree_max_features(raw: str) -> str | None:
    value = raw.strip().lower()
    if value == "none":
        return None
    if value not in {"sqrt", "log2"}:
        raise argparse.ArgumentTypeError("--tree-max-features must be sqrt, log2, or none")
    return value


def print_config(args: argparse.Namespace) -> None:
    print("== config ==")
    config = {
        "mode": args.mode,
        "seed": args.seed,
        "folds": args.folds,
        "drop_ratio": args.drop_ratio,
        "trusted_weight": args.trusted_weight,
        "models": ",".join(sorted(args.models)),
        "weak_c": args.weak_c,
        "final_c": args.final_c,
        "conf_weight_min": args.conf_weight_min,
        "conf_weight_max": args.conf_weight_max,
        "consistency_weight_min": args.consistency_weight_min,
        "consistency_weight_max": args.consistency_weight_max,
        "n_estimators": args.n_estimators,
        "min_samples_leaf": args.min_samples_leaf,
        "tree_max_features": args.tree_max_features,
        "tree_jobs": args.tree_jobs,
        "tune_bias": args.tune_bias,
        "bias_grid": ",".join(f"{value:g}" for value in args.bias_grid),
        "bias_rounds": args.bias_rounds,
        "metrics_csv": args.metrics_csv,
        "run_name": args.run_name,
    }
    for key, value in config.items():
        print(f"{key}: {value}")
    print()


def cv_metrics_row(
    args: argparse.Namespace,
    labels: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_rows: list[dict[str, float]],
) -> dict[str, object]:
    macro, priority_recall, score = score_like(y_true, y_pred, labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    row: dict[str, object] = {
        "run_name": args.run_name or f"drop{args.drop_ratio:g}_tw{args.trusted_weight:g}",
        "seed": args.seed,
        "folds": args.folds,
        "drop_ratio": args.drop_ratio,
        "trusted_weight": args.trusted_weight,
        "models": ",".join(sorted(args.models)),
        "weak_c": args.weak_c,
        "final_c": args.final_c,
        "conf_weight_min": args.conf_weight_min,
        "conf_weight_max": args.conf_weight_max,
        "consistency_weight_min": args.consistency_weight_min,
        "consistency_weight_max": args.consistency_weight_max,
        "n_estimators": args.n_estimators,
        "min_samples_leaf": args.min_samples_leaf,
        "tree_max_features": args.tree_max_features,
        "tree_jobs": args.tree_jobs,
        "tune_bias": args.tune_bias,
        "bias_grid": ",".join(f"{value:g}" for value in args.bias_grid),
        "bias_rounds": args.bias_rounds,
        "macro_f1": macro,
        "priority_recall": priority_recall,
        "score_like": score,
    }
    if fold_rows:
        fold_scores = np.array([item["score_like"] for item in fold_rows], dtype=np.float64)
        row["fold_score_mean"] = float(fold_scores.mean())
        row["fold_score_std"] = float(fold_scores.std(ddof=0))
    for idx, label in enumerate(labels):
        row[f"precision_{label}"] = float(precision[idx])
        row[f"recall_{label}"] = float(recall[idx])
        row[f"f1_{label}"] = float(f1[idx])
        row[f"support_{label}"] = int(support[idx])
    return row


def append_metrics_csv(path: str | None, row: dict[str, object]) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = not out_path.exists()
    pd.DataFrame([row]).to_csv(out_path, mode="a", header=header, index=False)
    print(f"\nappended metrics row to {out_path}")


def print_data_summary(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    print("== data summary ==")
    print(f"train rows: {len(train)}, trusted_valid rows: {len(valid)}")
    print(f"feature columns: {len(feature_columns(train))}")
    print("\nweak_label counts:")
    print(train["weak_label"].value_counts().to_string())
    print("\ntrusted label counts:")
    print(valid["label"].value_counts().to_string())
    print("\nweak_confidence:")
    desc = train["weak_confidence"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    print(desc.to_string())
    print("\nmean weak_confidence by annotator_group:")
    print(train.groupby("annotator_group")["weak_confidence"].agg(["count", "mean"]).round(4).to_string())
    print("\nmean weak_confidence by source_group:")
    print(train.groupby("source_group")["weak_confidence"].agg(["count", "mean"]).round(4).to_string())


def estimate_noise_matrix(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    cols = feature_columns(train)
    x_train = train[cols].to_numpy(dtype=np.float64)
    y_weak = train["weak_label"].to_numpy()
    weights = confidence_weights(train["weak_confidence"], args.conf_weight_min, args.conf_weight_max)

    weak_model = make_linear_model(args.seed, c_value=args.weak_c)
    fit_with_weights(weak_model, x_train, y_weak, weights)

    x_valid = valid[cols].to_numpy(dtype=np.float64)
    valid_probs = aligned_proba(weak_model, x_valid, labels)
    rows = []
    for label in labels:
        mask = valid["label"].to_numpy() == label
        if mask.sum() == 0:
            rows.append(np.full(len(labels), 1.0 / len(labels)))
        else:
            rows.append(valid_probs[mask].mean(axis=0))
    return pd.DataFrame(rows, index=labels, columns=labels)


def fit_baseline(
    train: pd.DataFrame,
    trusted: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
    seed: int,
) -> FittedBaseline:
    cols = feature_columns(train)
    x_train = train[cols].to_numpy(dtype=np.float64)
    y_weak = train["weak_label"].to_numpy()
    x_trusted = trusted[cols].to_numpy(dtype=np.float64)
    y_trusted = trusted["label"].to_numpy()

    weak_weights = confidence_weights(train["weak_confidence"], args.conf_weight_min, args.conf_weight_max)
    weak_model = make_linear_model(seed, c_value=args.weak_c)
    fit_with_weights(weak_model, x_train, y_weak, weak_weights)

    weak_probs = aligned_proba(weak_model, x_train, labels)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    weak_label_prob = np.array([weak_probs[i, label_to_idx[label]] for i, label in enumerate(y_weak)])

    drop_ratio = float(np.clip(args.drop_ratio, 0.0, 0.45))
    keep_threshold = np.quantile(weak_label_prob, drop_ratio)
    keep = weak_label_prob >= keep_threshold

    x_final = np.vstack([x_train[keep], x_trusted])
    y_final = np.concatenate([y_weak[keep], y_trusted])
    train_weights = weak_weights[keep] * (
        args.consistency_weight_min
        + (args.consistency_weight_max - args.consistency_weight_min) * weak_label_prob[keep]
    )
    trusted_weights = np.full(len(trusted), args.trusted_weight, dtype=np.float64)
    final_weights = np.concatenate([train_weights, trusted_weights])

    models: list[object] = []
    if "linear" in args.models:
        linear = make_linear_model(seed + 11, c_value=args.final_c)
        models.append(fit_with_weights(linear, x_final, y_final, final_weights))
    if "trees" in args.models:
        trees = make_tree_model(
            seed + 23,
            n_estimators=args.n_estimators,
            min_samples_leaf=args.min_samples_leaf,
            max_features=args.tree_max_features,
            n_jobs=args.tree_jobs,
        )
        models.append(fit_with_weights(trees, x_final, y_final, final_weights))
    if not models:
        raise ValueError("No model selected. Use --models linear,trees or at least one model name.")

    if args.tune_bias and len(trusted) > 0:
        trusted_probs = ensemble_proba(models, x_trusted, labels)
        multipliers = search_class_multipliers(
            trusted_probs,
            y_trusted,
            labels,
            grid=args.bias_grid,
            rounds=args.bias_rounds,
        )
    else:
        multipliers = np.ones(len(labels), dtype=np.float64)

    return FittedBaseline(labels=labels, models=models, class_multipliers=multipliers)


def run_cv(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], args: argparse.Namespace) -> None:
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    y_all = valid["label"].to_numpy()
    all_pred = np.empty(len(valid), dtype=object)
    fold_rows: list[dict[str, float]] = []

    print(f"== {args.folds}-fold trusted_valid CV ==")
    for fold, (fit_idx, eval_idx) in enumerate(splitter.split(valid, y_all), start=1):
        trusted_fit = valid.iloc[fit_idx].reset_index(drop=True)
        trusted_eval = valid.iloc[eval_idx].reset_index(drop=True)
        bundle = fit_baseline(train, trusted_fit, labels, args, seed=args.seed + 100 * fold)

        cols = feature_columns(train)
        x_eval = trusted_eval[cols].to_numpy(dtype=np.float64)
        probs = ensemble_proba(bundle.models, x_eval, labels)
        pred = predict_from_proba(probs, labels, bundle.class_multipliers)
        all_pred[eval_idx] = pred
        macro, priority_recall, score = score_like(trusted_eval["label"].to_numpy(), pred, labels)
        fold_rows.append(
            {
                "fold": fold,
                "macro_f1": macro,
                "priority_recall": priority_recall,
                "score_like": score,
            }
        )
        print(
            f"fold {fold}: macro_f1={macro:.5f}, "
            f"priority_recall={priority_recall:.5f}, score_like={score:.2f}"
        )

    macro, priority_recall, score = score_like(y_all, all_pred, labels)
    print("\n== out-of-fold summary ==")
    print(f"macro_f1={macro:.5f}, priority_recall={priority_recall:.5f}, score_like={score:.2f}")
    print("\nper-class report:")
    print(classification_report(y_all, all_pred, labels=labels, zero_division=0))
    print("confusion matrix rows=true cols=pred:")
    cm = confusion_matrix(y_all, all_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())
    append_metrics_csv(args.metrics_csv, cv_metrics_row(args, labels, y_all, all_pred, fold_rows))


def run_analyze(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], args: argparse.Namespace) -> None:
    print_data_summary(train, valid)
    print("\n== GLC-style estimated weak-label noise matrix ==")
    print("Rows are trusted true labels; columns are weak labels predicted by a weak-label model.")
    matrix = estimate_noise_matrix(train, valid, labels, args)
    print(matrix.round(3).to_string())


def run_predict(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], args: argparse.Namespace) -> None:
    test_path = Path(args.data_dir) / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(test_path)

    print("WARNING: predict mode reads test.csv and writes a submission file.")
    print("For A1 compliance, run this yourself locally and record the command in your writeup.")
    test = pd.read_csv(test_path)
    bundle = fit_baseline(train, valid, labels, args, seed=args.seed)

    cols = feature_columns(train)
    x_test = test[cols].to_numpy(dtype=np.float64)
    probs = ensemble_proba(bundle.models, x_test, labels)
    pred = predict_from_proba(probs, labels, bundle.class_multipliers)
    out = pd.DataFrame({"id": test["id"], "label": pred})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path}")
    print("next check:")
    print(
        f"python {Path(args.data_dir) / 'check_format.py'} {out_path} "
        f"--test-csv {test_path} --label-map {Path(args.data_dir) / 'label_map.json'}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Beginner robust baseline for NS-2026-06.")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory containing train.csv and trusted_valid.csv",
    )
    parser.add_argument("--mode", choices=["analyze", "cv", "predict"], default="cv")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="output path used only by --mode predict")
    parser.add_argument("--seed", type=int, default=260606)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--drop-ratio", type=float, default=0.16, help="drop this fraction of least-consistent weak labels")
    parser.add_argument("--trusted-weight", type=float, default=5.0, help="sample weight for trusted rows")
    parser.add_argument("--models", default="linear,trees", help="comma-separated: linear,trees")
    parser.add_argument("--weak-c", type=float, default=2.0, help="C for the weak-label logistic model")
    parser.add_argument("--final-c", type=float, default=1.2, help="C for the final logistic model")
    parser.add_argument("--conf-weight-min", type=float, default=0.35, help="minimum weak_confidence sample weight")
    parser.add_argument("--conf-weight-max", type=float, default=1.0, help="maximum weak_confidence sample weight")
    parser.add_argument(
        "--consistency-weight-min",
        type=float,
        default=0.25,
        help="minimum multiplier from weak-label consistency probability",
    )
    parser.add_argument(
        "--consistency-weight-max",
        type=float,
        default=1.0,
        help="maximum multiplier from weak-label consistency probability",
    )
    parser.add_argument("--n-estimators", type=int, default=350, help="trees used when --models includes trees")
    parser.add_argument("--min-samples-leaf", type=int, default=2, help="ExtraTrees min_samples_leaf")
    parser.add_argument("--tree-jobs", type=int, default=-1, help="ExtraTrees n_jobs; use 1 when running many CV jobs in parallel")
    parser.add_argument(
        "--tree-max-features",
        type=parse_tree_max_features,
        default="sqrt",
        help="ExtraTrees max_features: sqrt, log2, or none",
    )
    parser.add_argument("--tune-bias", action="store_true", help="tune class multipliers on trusted rows")
    parser.add_argument(
        "--bias-grid",
        type=lambda raw: parse_float_list(raw, "--bias-grid"),
        default=parse_float_list("0.65,0.8,1.0,1.2,1.45,1.75", "--bias-grid"),
        help="comma-separated positive class multiplier candidates",
    )
    parser.add_argument("--bias-rounds", type=int, default=3, help="coordinate-search rounds for --tune-bias")
    parser.add_argument("--metrics-csv", default=None, help="append CV summary metrics to this CSV path")
    parser.add_argument("--run-name", default="", help="optional experiment name written to --metrics-csv")
    args = parser.parse_args()
    args.models = {name.strip() for name in args.models.split(",") if name.strip()}
    if args.conf_weight_min < 0 or args.conf_weight_max <= args.conf_weight_min:
        parser.error("--conf-weight-max must be greater than --conf-weight-min, and min must be non-negative")
    if args.consistency_weight_min < 0 or args.consistency_weight_max <= args.consistency_weight_min:
        parser.error(
            "--consistency-weight-max must be greater than --consistency-weight-min, "
            "and min must be non-negative"
        )
    if args.min_samples_leaf < 1:
        parser.error("--min-samples-leaf must be >= 1")
    if args.tree_jobs == 0:
        parser.error("--tree-jobs cannot be 0")
    if args.bias_rounds < 1:
        parser.error("--bias-rounds must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    print_config(args)
    data_dir = Path(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    valid = pd.read_csv(data_dir / "trusted_valid.csv")
    labels = load_label_map(data_dir)

    if args.mode == "analyze":
        run_analyze(train, valid, labels, args)
    elif args.mode == "cv":
        run_cv(train, valid, labels, args)
    elif args.mode == "predict":
        run_predict(train, valid, labels, args)
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
