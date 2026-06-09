#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PRIORITY_LABELS = {"computer_hardware", "medical_health", "space_science"}
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_OUT_PATH = PACKAGE_ROOT / "submission" / "glc_results.csv"


@dataclass
class FittedGLC:
    labels: list[str]
    feature_cols: list[str]
    scaler: StandardScaler
    model: nn.Module
    class_multipliers: np.ndarray
    device: torch.device


class MLPClassifier(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for width in hidden:
            layers.extend(
                [
                    nn.Linear(prev, width),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = width
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_label_map(data_dir: Path) -> list[str]:
    with open(data_dir / "label_map.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    labels = data.get("labels", data)
    if isinstance(labels, dict):
        return list(labels.keys())
    return [str(item["name"] if isinstance(item, dict) else item) for item in labels]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("f")]


def label_to_index(labels: list[str]) -> dict[str, int]:
    return {label: idx for idx, label in enumerate(labels)}


def encode_labels(values: pd.Series | np.ndarray, labels: list[str]) -> np.ndarray:
    mapping = label_to_index(labels)
    return np.array([mapping[str(value)] for value in values], dtype=np.int64)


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


def group_confidence_weights(train: pd.DataFrame, column: str, min_weight: float) -> np.ndarray:
    if column not in train.columns or min_weight >= 1.0:
        return np.ones(len(train), dtype=np.float64)
    means = train.groupby(column)["weak_confidence"].mean()
    lo, hi = float(means.min()), float(means.max())
    if abs(hi - lo) < 1e-12:
        return np.ones(len(train), dtype=np.float64)
    scaled = (means - lo) / (hi - lo)
    group_weights = min_weight + (1.0 - min_weight) * scaled
    return train[column].map(group_weights).fillna(1.0).to_numpy(dtype=np.float64)


def make_weak_model(seed: int, c_value: float) -> Pipeline:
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


def fit_with_weights(model: Pipeline, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Pipeline:
    model.fit(x, y, clf__sample_weight=weights)
    return model


def aligned_proba(model: Pipeline, x: np.ndarray, labels: list[str]) -> np.ndarray:
    raw = model.predict_proba(x)
    classes = list(model.named_steps["clf"].classes_)
    out = np.zeros((len(x), len(labels)), dtype=np.float64)
    for model_idx, label in enumerate(classes):
        if label in labels:
            out[:, labels.index(label)] = raw[:, model_idx]
    row_sum = out.sum(axis=1, keepdims=True)
    return out / np.maximum(row_sum, 1e-12)


def smooth_and_blend_transition(matrix: np.ndarray, smoothing: float, identity_blend: float) -> np.ndarray:
    n_classes = matrix.shape[0]
    out = matrix.astype(np.float64).copy()
    out = out + smoothing
    out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    if identity_blend > 0:
        out = (1.0 - identity_blend) * out + identity_blend * np.eye(n_classes, dtype=np.float64)
        out = out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out


def estimate_transition_matrix(
    probs: np.ndarray,
    true_labels: np.ndarray,
    labels: list[str],
    smoothing: float,
    identity_blend: float,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    rows = []
    for idx, label in enumerate(labels):
        mask = true_labels == label
        if mask.sum() == 0:
            if fallback is None:
                rows.append(np.eye(len(labels))[idx])
            else:
                rows.append(fallback[idx])
        else:
            rows.append(probs[mask].mean(axis=0))
    matrix = np.vstack(rows)
    return smooth_and_blend_transition(matrix, smoothing=smoothing, identity_blend=identity_blend)


def estimate_source_transitions(
    trusted: pd.DataFrame,
    valid_probs: np.ndarray,
    labels: list[str],
    global_transition: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    source_matrices: dict[str, np.ndarray] = {}
    if "source_group" not in trusted.columns or args.source_transition_weight <= 0:
        return source_matrices

    true = trusted["label"].to_numpy()
    for source, indices in trusted.groupby("source_group").indices.items():
        raw = global_transition.copy()
        source_idx = np.array(list(indices), dtype=np.int64)
        for label_idx, label in enumerate(labels):
            mask = true[source_idx] == label
            if int(mask.sum()) >= args.source_min_count:
                raw[label_idx] = valid_probs[source_idx[mask]].mean(axis=0)
        source_matrices[str(source)] = smooth_and_blend_transition(
            raw,
            smoothing=args.transition_smoothing,
            identity_blend=args.transition_identity_blend,
        )
    return source_matrices


def sample_transitions(
    sources: pd.Series,
    global_transition: np.ndarray,
    source_transitions: dict[str, np.ndarray],
    source_weight: float,
) -> np.ndarray:
    mats = np.repeat(global_transition[None, :, :], len(sources), axis=0)
    if not source_transitions or source_weight <= 0:
        return mats
    for idx, source in enumerate(sources.astype(str).to_numpy()):
        source_matrix = source_transitions.get(source)
        if source_matrix is not None:
            mats[idx] = (1.0 - source_weight) * global_transition + source_weight * source_matrix
            mats[idx] = mats[idx] / np.maximum(mats[idx].sum(axis=1, keepdims=True), 1e-12)
    return mats


def class_weights_from_indices(
    y: np.ndarray,
    n_classes: int,
    power: float,
    labels: list[str],
    priority_weight: float,
) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    weights = np.power(np.maximum(counts.mean(), 1.0) / np.maximum(counts, 1.0), power)
    weights = weights / max(weights.mean(), 1e-12)
    if priority_weight != 1.0:
        for idx, label in enumerate(labels):
            if label in PRIORITY_LABELS:
                weights[idx] *= priority_weight
        weights = weights / max(weights.mean(), 1e-12)
    return weights.astype(np.float32)


def parse_hidden(raw: str) -> list[int]:
    if not raw.strip():
        return []
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("--hidden values must be positive integers")
    return values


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


def parse_nonnegative_float_list(raw: str, arg_name: str) -> np.ndarray:
    try:
        values = np.array([float(item.strip()) for item in raw.split(",") if item.strip()], dtype=np.float64)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{arg_name} must be a comma-separated float list") from exc
    if len(values) == 0:
        raise argparse.ArgumentTypeError(f"{arg_name} must contain at least one value")
    if np.any(values < 0):
        raise argparse.ArgumentTypeError(f"{arg_name} values must be non-negative")
    return values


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
            best_value = multipliers[class_idx]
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


def select_device(raw: str) -> torch.device:
    value = raw.lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def train_glc_network(
    x_weak: np.ndarray,
    y_weak: np.ndarray,
    weak_weights: np.ndarray,
    transitions: np.ndarray,
    x_trusted: np.ndarray,
    y_trusted: np.ndarray,
    labels: list[str],
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> nn.Module:
    set_seed(seed)
    n_classes = len(labels)
    model = MLPClassifier(
        n_features=x_weak.shape[1],
        n_classes=n_classes,
        hidden=args.hidden,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weak_class_weights = class_weights_from_indices(
        y_weak,
        n_classes,
        power=args.class_weight_power,
        labels=labels,
        priority_weight=args.priority_weight,
    )
    trusted_class_weights = class_weights_from_indices(
        y_trusted,
        n_classes,
        power=args.class_weight_power,
        labels=labels,
        priority_weight=args.priority_weight,
    )

    weak_ds = TensorDataset(
        torch.tensor(x_weak, dtype=torch.float32),
        torch.tensor(y_weak, dtype=torch.long),
        torch.tensor(weak_weights, dtype=torch.float32),
        torch.tensor(transitions, dtype=torch.float32),
    )
    trusted_ds = TensorDataset(
        torch.tensor(x_trusted, dtype=torch.float32),
        torch.tensor(y_trusted, dtype=torch.long),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    weak_loader = DataLoader(weak_ds, batch_size=args.batch_size, shuffle=True, generator=generator)
    trusted_loader = DataLoader(
        trusted_ds,
        batch_size=args.trusted_batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
    )
    trusted_batches = list(trusted_loader)
    weak_class_weights_t = torch.tensor(weak_class_weights, dtype=torch.float32, device=device)
    trusted_class_weights_t = torch.tensor(trusted_class_weights, dtype=torch.float32, device=device)

    eps = 1e-8
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        trusted_offset = (epoch - 1) % max(len(trusted_batches), 1)
        for step, weak_batch in enumerate(weak_loader):
            xb, yb, wb, tb = [item.to(device) for item in weak_batch]
            trusted_x, trusted_y = trusted_batches[(step + trusted_offset) % len(trusted_batches)]
            trusted_x = trusted_x.to(device)
            trusted_y = trusted_y.to(device)

            optimizer.zero_grad(set_to_none=True)

            clean_probs = torch.softmax(model(xb), dim=1)
            noisy_probs = torch.bmm(clean_probs.unsqueeze(1), tb).squeeze(1)
            weak_ce = -torch.log(noisy_probs.gather(1, yb.view(-1, 1)).squeeze(1).clamp_min(eps))
            weak_loss = (weak_ce * wb * weak_class_weights_t[yb]).mean()

            trusted_logits = model(trusted_x)
            trusted_ce = nn.functional.cross_entropy(
                trusted_logits,
                trusted_y,
                weight=trusted_class_weights_t,
                reduction="none",
                label_smoothing=args.trusted_label_smoothing,
            )
            trusted_loss = trusted_ce.mean()

            loss = weak_loss + args.trusted_weight * trusted_loss
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        if args.verbose_epochs and (epoch == 1 or epoch % args.verbose_epochs == 0 or epoch == args.epochs):
            print(f"epoch {epoch:03d}: loss={np.mean(losses):.5f}")

    return model


def torch_predict_proba(bundle: FittedGLC, x: np.ndarray, batch_size: int) -> np.ndarray:
    bundle.model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.tensor(x[start : start + batch_size], dtype=torch.float32, device=bundle.device)
            out = torch.softmax(bundle.model(batch), dim=1).cpu().numpy()
            probs.append(out)
    return np.vstack(probs)


def predict_clean_proba(bundle: FittedGLC, df: pd.DataFrame, batch_size: int) -> np.ndarray:
    x = bundle.scaler.transform(df[bundle.feature_cols].to_numpy(dtype=np.float32))
    return torch_predict_proba(bundle, x, batch_size=batch_size)


def build_noise_inputs(
    train: pd.DataFrame,
    trusted: pd.DataFrame,
    labels: list[str],
    cols: list[str],
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train = train[cols].to_numpy(dtype=np.float64)
    x_trusted = trusted[cols].to_numpy(dtype=np.float64)
    y_weak = train["weak_label"].to_numpy()

    confidence = confidence_weights(train["weak_confidence"], args.conf_weight_min, args.conf_weight_max)
    weak_model = make_weak_model(seed, c_value=args.weak_c)
    fit_with_weights(weak_model, x_train, y_weak, confidence)

    weak_probs = aligned_proba(weak_model, x_train, labels)
    valid_probs = aligned_proba(weak_model, x_trusted, labels)
    mapping = label_to_index(labels)
    weak_label_prob = np.array([weak_probs[i, mapping[label]] for i, label in enumerate(y_weak)])

    global_transition = estimate_transition_matrix(
        valid_probs,
        trusted["label"].to_numpy(),
        labels,
        smoothing=args.transition_smoothing,
        identity_blend=args.transition_identity_blend,
    )
    source_transitions = estimate_source_transitions(trusted, valid_probs, labels, global_transition, args)

    drop_ratio = float(np.clip(args.drop_ratio, 0.0, 0.45))
    keep_threshold = np.quantile(weak_label_prob, drop_ratio)
    keep = weak_label_prob >= keep_threshold

    weights = confidence * (
        args.consistency_weight_min
        + (args.consistency_weight_max - args.consistency_weight_min) * weak_label_prob
    )
    weights *= group_confidence_weights(train, "annotator_group", args.annotator_weight_min)
    weights *= group_confidence_weights(train, "source_group", args.source_weight_min)

    kept_train = train.loc[keep].reset_index(drop=True)
    kept_weights = weights[keep].astype(np.float32)
    transitions = sample_transitions(
        kept_train["source_group"],
        global_transition,
        source_transitions,
        source_weight=args.source_transition_weight,
    ).astype(np.float32)

    print("== adjusted GLC noise summary ==")
    print(f"kept weak rows: {len(kept_train)} / {len(train)}")
    print("global transition rows=true clean cols=observed weak:")
    print(pd.DataFrame(global_transition, index=labels, columns=labels).round(3).to_string())
    if source_transitions:
        print(f"source-specific transition matrices: {len(source_transitions)}")

    return kept_train, kept_weights, transitions, global_transition, weak_label_prob


def fit_glc(
    train: pd.DataFrame,
    trusted: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
    seed: int,
) -> FittedGLC:
    set_seed(seed)
    cols = feature_columns(train)
    kept_train, weak_weights, transitions, _global_transition, _weak_label_prob = build_noise_inputs(
        train,
        trusted,
        labels,
        cols,
        args,
        seed=seed,
    )

    scaler = StandardScaler()
    scaler.fit(
        np.vstack(
            [
                kept_train[cols].to_numpy(dtype=np.float32),
                trusted[cols].to_numpy(dtype=np.float32),
            ]
        )
    )
    x_weak = scaler.transform(kept_train[cols].to_numpy(dtype=np.float32)).astype(np.float32)
    x_trusted = scaler.transform(trusted[cols].to_numpy(dtype=np.float32)).astype(np.float32)
    y_weak = encode_labels(kept_train["weak_label"], labels)
    y_trusted = encode_labels(trusted["label"], labels)

    device = select_device(args.device)
    model = train_glc_network(
        x_weak,
        y_weak,
        weak_weights,
        transitions,
        x_trusted,
        y_trusted,
        labels,
        args,
        seed=seed + 71,
        device=device,
    )

    bundle = FittedGLC(
        labels=labels,
        feature_cols=cols,
        scaler=scaler,
        model=model,
        class_multipliers=np.ones(len(labels), dtype=np.float64),
        device=device,
    )

    if args.tune_bias and len(trusted) > 0:
        trusted_probs = predict_clean_proba(bundle, trusted, batch_size=args.predict_batch_size)
        bundle.class_multipliers = search_class_multipliers(
            trusted_probs,
            trusted["label"].to_numpy(),
            labels,
            grid=args.bias_grid,
            rounds=args.bias_rounds,
        )
    bundle.class_multipliers = bundle.class_multipliers * args.post_multipliers
    return bundle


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
        "run_name": args.run_name or "glc_adjusted",
        "seed": args.seed,
        "folds": args.folds,
        "drop_ratio": args.drop_ratio,
        "trusted_weight": args.trusted_weight,
        "weak_c": args.weak_c,
        "conf_weight_min": args.conf_weight_min,
        "conf_weight_max": args.conf_weight_max,
        "consistency_weight_min": args.consistency_weight_min,
        "consistency_weight_max": args.consistency_weight_max,
        "transition_smoothing": args.transition_smoothing,
        "transition_identity_blend": args.transition_identity_blend,
        "source_transition_weight": args.source_transition_weight,
        "source_min_count": args.source_min_count,
        "annotator_weight_min": args.annotator_weight_min,
        "source_weight_min": args.source_weight_min,
        "hidden": ",".join(str(item) for item in args.hidden),
        "dropout": args.dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "trusted_batch_size": args.trusted_batch_size,
        "class_weight_power": args.class_weight_power,
        "priority_weight": args.priority_weight,
        "post_multipliers": ",".join(f"{value:g}" for value in args.post_multipliers),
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


def run_cv(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], args: argparse.Namespace) -> None:
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    y_all = valid["label"].to_numpy()
    all_pred = np.empty(len(valid), dtype=object)
    fold_rows: list[dict[str, float]] = []

    print(f"== {args.folds}-fold trusted_valid CV ==")
    for fold, (fit_idx, eval_idx) in enumerate(splitter.split(valid, y_all), start=1):
        print(f"\n== fold {fold} ==")
        trusted_fit = valid.iloc[fit_idx].reset_index(drop=True)
        trusted_eval = valid.iloc[eval_idx].reset_index(drop=True)
        bundle = fit_glc(train, trusted_fit, labels, args, seed=args.seed + 100 * fold)

        probs = predict_clean_proba(bundle, trusted_eval, batch_size=args.predict_batch_size)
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
    cols = feature_columns(train)
    _kept_train, _weights, _transitions, global_transition, weak_label_prob = build_noise_inputs(
        train,
        valid,
        labels,
        cols,
        args,
        seed=args.seed,
    )
    print("\nweak-label self-probability quantiles:")
    print(pd.Series(weak_label_prob).describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).to_string())
    print("\nglobal transition diagonal:")
    print(pd.Series(np.diag(global_transition), index=labels).round(4).to_string())


def run_predict(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], args: argparse.Namespace) -> None:
    test_path = Path(args.data_dir) / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(test_path)

    print("WARNING: predict mode reads test.csv and writes a submission file.")
    print("For A1 compliance, run this yourself locally and record the command in your writeup.")
    test = pd.read_csv(test_path)
    bundle = fit_glc(train, valid, labels, args, seed=args.seed)
    probs = predict_clean_proba(bundle, test, batch_size=args.predict_batch_size)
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


def print_config(args: argparse.Namespace) -> None:
    print("== config ==")
    config = {
        "mode": args.mode,
        "seed": args.seed,
        "folds": args.folds,
        "drop_ratio": args.drop_ratio,
        "trusted_weight": args.trusted_weight,
        "weak_c": args.weak_c,
        "conf_weight_min": args.conf_weight_min,
        "conf_weight_max": args.conf_weight_max,
        "consistency_weight_min": args.consistency_weight_min,
        "consistency_weight_max": args.consistency_weight_max,
        "transition_smoothing": args.transition_smoothing,
        "transition_identity_blend": args.transition_identity_blend,
        "source_transition_weight": args.source_transition_weight,
        "source_min_count": args.source_min_count,
        "annotator_weight_min": args.annotator_weight_min,
        "source_weight_min": args.source_weight_min,
        "hidden": ",".join(str(item) for item in args.hidden),
        "dropout": args.dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "trusted_batch_size": args.trusted_batch_size,
        "class_weight_power": args.class_weight_power,
        "priority_weight": args.priority_weight,
        "post_multipliers": ",".join(f"{value:g}" for value in args.post_multipliers),
        "device": args.device,
        "torch_threads": args.torch_threads,
        "tune_bias": args.tune_bias,
        "bias_grid": ",".join(f"{value:g}" for value in args.bias_grid),
        "bias_rounds": args.bias_rounds,
        "metrics_csv": args.metrics_csv,
        "run_name": args.run_name,
    }
    for key, value in config.items():
        print(f"{key}: {value}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adjusted GLC-style robust classifier for NS-2026-06.")
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory containing train.csv and trusted_valid.csv",
    )
    parser.add_argument("--mode", choices=["analyze", "cv", "predict"], default="cv")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="output path used only by --mode predict")
    parser.add_argument("--seed", type=int, default=260606)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--drop-ratio", type=float, default=0.04)
    parser.add_argument("--trusted-weight", type=float, default=0.25, help="clean trusted loss multiplier")
    parser.add_argument("--weak-c", type=float, default=0.75, help="C for weak-label logistic model used to estimate GLC matrix")
    parser.add_argument("--conf-weight-min", type=float, default=0.20)
    parser.add_argument("--conf-weight-max", type=float, default=1.0)
    parser.add_argument("--consistency-weight-min", type=float, default=0.10)
    parser.add_argument("--consistency-weight-max", type=float, default=1.0)
    parser.add_argument("--annotator-weight-min", type=float, default=0.70)
    parser.add_argument("--source-weight-min", type=float, default=0.85)
    parser.add_argument("--transition-smoothing", type=float, default=0.015)
    parser.add_argument("--transition-identity-blend", type=float, default=0.08)
    parser.add_argument("--source-transition-weight", type=float, default=0.35)
    parser.add_argument("--source-min-count", type=int, default=12)
    parser.add_argument("--hidden", type=parse_hidden, default=parse_hidden("128,64"))
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--trusted-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--class-weight-power", type=float, default=0.50)
    parser.add_argument("--priority-weight", type=float, default=1.0)
    parser.add_argument(
        "--post-multipliers",
        type=lambda raw: parse_nonnegative_float_list(raw, "--post-multipliers"),
        default=parse_nonnegative_float_list("1,1,1,1,1,1", "--post-multipliers"),
        help="comma-separated final class multipliers in label_map order",
    )
    parser.add_argument("--trusted-label-smoothing", type=float, default=0.02)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or auto")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--predict-batch-size", type=int, default=1024)
    parser.add_argument("--verbose-epochs", type=int, default=0, help="print training loss every N epochs; 0 disables")
    parser.add_argument("--tune-bias", action="store_true", help="tune class multipliers on trusted rows")
    parser.add_argument(
        "--bias-grid",
        type=lambda raw: parse_float_list(raw, "--bias-grid"),
        default=parse_float_list("0.65,0.8,1.0,1.2,1.45,1.75", "--bias-grid"),
        help="comma-separated positive class multiplier candidates",
    )
    parser.add_argument("--bias-rounds", type=int, default=3)
    parser.add_argument("--metrics-csv", default=None, help="append CV summary metrics to this CSV path")
    parser.add_argument("--run-name", default="", help="optional experiment name written to --metrics-csv")
    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be >= 2")
    if not 0 <= args.drop_ratio <= 0.45:
        parser.error("--drop-ratio must be between 0 and 0.45")
    if args.conf_weight_min < 0 or args.conf_weight_max <= args.conf_weight_min:
        parser.error("--conf-weight-max must be greater than --conf-weight-min, and min must be non-negative")
    if args.consistency_weight_min < 0 or args.consistency_weight_max <= args.consistency_weight_min:
        parser.error("--consistency-weight-max must be greater than --consistency-weight-min")
    if not 0 <= args.annotator_weight_min <= 1 or not 0 <= args.source_weight_min <= 1:
        parser.error("--annotator-weight-min and --source-weight-min must be in [0, 1]")
    if not 0 <= args.transition_identity_blend <= 1:
        parser.error("--transition-identity-blend must be in [0, 1]")
    if not 0 <= args.source_transition_weight <= 1:
        parser.error("--source-transition-weight must be in [0, 1]")
    if args.transition_smoothing < 0:
        parser.error("--transition-smoothing must be non-negative")
    if args.source_min_count < 1:
        parser.error("--source-min-count must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 1 or args.trusted_batch_size < 1:
        parser.error("--batch-size and --trusted-batch-size must be >= 1")
    if args.torch_threads < 1:
        parser.error("--torch-threads must be >= 1")
    if not 0 <= args.trusted_label_smoothing < 1:
        parser.error("--trusted-label-smoothing must be in [0, 1)")
    if args.bias_rounds < 1:
        parser.error("--bias-rounds must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    print_config(args)
    data_dir = Path(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    valid = pd.read_csv(data_dir / "trusted_valid.csv")
    labels = load_label_map(data_dir)
    if len(args.post_multipliers) != len(labels):
        raise ValueError(f"--post-multipliers must have {len(labels)} values in label_map order: {labels}")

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
