import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score, classification_report, confusion_matrix

from common import HIGH_RISK, LABELS, load_jsonl


def score_predictions(y_true, y_pred, risk_score):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    high_true = np.asarray([y in HIGH_RISK for y in y_true], dtype=int)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro")
    high_ok = np.asarray([(t in HIGH_RISK) and (p == t) for t, p in zip(y_true, y_pred)], dtype=int)
    high_recall = high_ok.sum() / max(1, high_true.sum())
    try:
        auc = roc_auc_score(high_true, risk_score)
    except ValueError:
        auc = float("nan")
    return {
        "macro_f1": macro_f1,
        "high_recall": high_recall,
        "auc": auc,
        "score_800": 500 * macro_f1 + 200 * high_recall + (0 if np.isnan(auc) else 100 * auc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", default="data/train.jsonl")
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    truth = {r["id"]: r for r in load_jsonl(args.truth)}
    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    y_true, y_pred, risk = [], [], []
    for item in preds:
        if item["id"] not in truth:
            continue
        y_true.append(truth[item["id"]]["label"])
        y_pred.append(item["label"])
        risk.append(float(item["risk_score"]))

    metrics = score_predictions(y_true, y_pred, risk)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0))
    print(confusion_matrix(y_true, y_pred, labels=LABELS))


if __name__ == "__main__":
    main()
