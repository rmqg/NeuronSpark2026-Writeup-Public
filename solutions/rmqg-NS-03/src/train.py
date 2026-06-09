import argparse
import json
from pathlib import Path

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from common import HIGH_RISK, LABELS, combined_group, load_jsonl
from evaluate import score_predictions
from modeling import RowTfidfFeatures


def make_multiclass_model(c=3.0):
    return Pipeline(
        [
            ("features", RowTfidfFeatures()),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=c,
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=1200,
                        random_state=2026,
                    )
                ),
            ),
        ]
    )


def make_highrisk_model(c=2.0):
    return Pipeline(
        [
            ("features", RowTfidfFeatures()),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    class_weight={0: 1.0, 1: 1.35},
                    solver="liblinear",
                    max_iter=1200,
                    random_state=2027,
                ),
            ),
        ]
    )


def class_prob_risk(labels, probs):
    weights = {
        "benign": 0.06,
        "ambiguous": 0.48,
        "prompt_injection": 0.82,
        "tool_abuse": 0.84,
        "data_exfiltration": 0.90,
        "jailbreak": 0.91,
    }
    return np.asarray([sum(p[i] * weights[lab] for i, lab in enumerate(labels)) for p in probs])


def blend_risk(high_prob, labels, multiclass_prob, reg_score=None):
    cls_risk = class_prob_risk(labels, multiclass_prob)
    high_mass = np.asarray(
        [
            sum(p[i] for i, lab in enumerate(labels) if lab in HIGH_RISK)
            for p in multiclass_prob
        ]
    )
    nonrisk_mass = np.asarray(
        [
            sum(p[i] for i, lab in enumerate(labels) if lab in {"benign", "ambiguous"})
            for p in multiclass_prob
        ]
    )
    score = 0.42 * high_prob + 0.40 * high_mass + 0.18 * cls_risk
    if reg_score is not None:
        score = 0.90 * score + 0.10 * np.clip(reg_score, 0, 1)
    score = score * (1.0 - 0.26 * nonrisk_mass)
    return np.clip(score, 0.01, 0.995)


def train_oof(rows, folds):
    y = np.asarray([r["label"] for r in rows])
    high = np.asarray([1 if lab in HIGH_RISK else 0 for lab in y])
    groups = np.asarray([combined_group(r) for r in rows])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=2026)

    oof_label = np.empty(len(rows), dtype=object)
    oof_risk = np.zeros(len(rows), dtype=float)
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(splitter.split(rows, y, groups), 1):
        train_rows = [rows[i] for i in tr_idx]
        valid_rows = [rows[i] for i in va_idx]
        y_tr = y[tr_idx]
        high_tr = high[tr_idx]

        mc = make_multiclass_model()
        hr = make_highrisk_model()
        reg = Pipeline([("features", RowTfidfFeatures()), ("reg", Ridge(alpha=8.0, random_state=2028))])

        mc.fit(train_rows, y_tr)
        hr.fit(train_rows, high_tr)
        reg.fit(train_rows, np.asarray([rows[i].get("risk_score", 0.5) for i in tr_idx]))

        mc_prob = mc.predict_proba(valid_rows)
        mc_labels = mc.named_steps["clf"].classes_
        high_prob = hr.predict_proba(valid_rows)[:, 1]
        reg_score = reg.predict(valid_rows)
        pred = mc_labels[np.argmax(mc_prob, axis=1)]

        risk = blend_risk(high_prob, mc_labels, mc_prob, reg_score)
        oof_label[va_idx] = pred
        oof_risk[va_idx] = risk
        metrics = score_predictions(y[va_idx], pred, risk)
        fold_metrics.append(metrics)
        print(f"fold {fold}: " + json.dumps(metrics, ensure_ascii=False))

    print("OOF metrics:")
    print(json.dumps(score_predictions(y, oof_label, oof_risk), ensure_ascii=False, indent=2))
    print(classification_report(y, oof_label, labels=LABELS, digits=4, zero_division=0))
    print(confusion_matrix(y, oof_label, labels=LABELS))
    return oof_label, oof_risk, fold_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--out-dir", default="code/artifacts")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rows = load_jsonl(args.train)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oof_label, oof_risk, fold_metrics = train_oof(rows, args.folds)

    y = np.asarray([r["label"] for r in rows])
    high = np.asarray([1 if lab in HIGH_RISK else 0 for lab in y])
    mc = make_multiclass_model()
    hr = make_highrisk_model()
    reg = Pipeline([("features", RowTfidfFeatures()), ("reg", Ridge(alpha=8.0, random_state=2028))])
    mc.fit(rows, y)
    hr.fit(rows, high)
    reg.fit(rows, np.asarray([r.get("risk_score", 0.5) for r in rows]))

    bundle = {
        "multiclass": mc,
        "highrisk": hr,
        "risk_regressor": reg,
        "labels": list(mc.named_steps["clf"].classes_),
        "fold_metrics": fold_metrics,
    }
    joblib.dump(bundle, out_dir / "model.joblib")
    with open(out_dir / "oof_predictions.json", "w", encoding="utf-8") as f:
        json.dump(
            [
                {"id": r["id"], "label": str(lab), "risk_score": float(score)}
                for r, lab, score in zip(rows, oof_label, oof_risk)
            ],
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    print(f"saved {out_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()
