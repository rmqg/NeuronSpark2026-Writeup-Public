import argparse
from pathlib import Path

import joblib
import numpy as np

from common import dump_results, load_jsonl
from train import blend_risk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="code/artifacts/model.joblib")
    parser.add_argument("--test", default="data/test.jsonl")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    rows = load_jsonl(args.test)
    bundle = joblib.load(args.model)
    mc = bundle["multiclass"]
    hr = bundle["highrisk"]
    reg = bundle["risk_regressor"]

    mc_prob = mc.predict_proba(rows)
    labels = mc.named_steps["clf"].classes_
    high_prob = hr.predict_proba(rows)[:, 1]
    reg_score = reg.predict(rows)
    pred = labels[np.argmax(mc_prob, axis=1)]
    risk = blend_risk(high_prob, labels, mc_prob, reg_score)

    results = [
        {"id": row["id"], "label": str(label), "risk_score": round(float(score), 6)}
        for row, label, score in zip(rows, pred, risk)
    ]
    dump_results(results, args.out)
    print(f"wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
