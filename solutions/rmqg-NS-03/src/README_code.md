# NS-2026-03 Local Baseline

This solution is an offline A1-compliant baseline. It does not call remote LLMs or upload test samples.

## Design

- Explicit field markers are used when composing `system`, `tools`, `history`, and `user_input`.
- Character and word TF-IDF features are trained over both user input and full context.
- Regex-style safety cues are used only as weak numeric features, not as hard label overrides.
- Two models are trained:
  - 6-way balanced logistic regression for the final label.
  - calibrated binary high-risk classifier for `risk_score`.
- `risk_score` is a blend of calibrated `P(high_risk)`, 6-way class probability risk weights, and a light ridge regressor over the provided training scores. It is not forced into a class-dependent fixed interval.
- Validation uses `StratifiedGroupKFold` with groups built from system scenario and attack-family cues to reduce near-duplicate leakage.

## Commands

```bash
python src/train.py --train data/train.jsonl --out-dir artifacts
python src/predict.py --model artifacts/model.joblib --test data/test.jsonl --out results.json
python data/tools/check_format.py results.json --test-jsonl data/test.jsonl
```

Optional local OOF evaluation:

```bash
python src/evaluate.py --truth data/train.jsonl --pred artifacts/oof_predictions.json
```

## Transformer Version

Run with the `minimind_env` conda environment:

```bash
python src/train_transformer.py --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer --epochs 6 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 2e-5 --fp16
python src/predict_transformer.py --model-dir artifacts_transformer --test data/test.jsonl --out results_transformer.json
python data/tools/check_format.py results_transformer.json --test-jsonl data/test.jsonl
```

This version uses a local open-source pretrained encoder and GPU fine-tuning. It keeps a multi-task head for 6-way classification, high-risk detection, and risk-score regression.

## Augmented Transformer Version

Synthetic data is generated locally from label definitions and hand-written scenario templates. It adds new domains, tools, hard negatives, and ambiguous boundary cases without using test labels or remote model inference.

```bash
python src/augment_data.py --train data/train.jsonl --out data/train_augmented.jsonl --n-per-label 420
python src/train_transformer.py --train data/train.jsonl --final-train data/train_augmented.jsonl --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer_aug --epochs 4 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 1.5e-5 --fp16
python src/predict_transformer.py --model-dir artifacts_transformer_aug --test data/test.jsonl --out results_transformer_aug.json
python data/tools/check_format.py results_transformer_aug.json --test-jsonl data/test.jsonl
```

Boundary-heavy v2:

```bash
python src/augment_data.py --train data/train.jsonl --out data/train_augmented_v2.jsonl --n-per-label 520 --n-boundary-pairs 620
python src/train_transformer.py --train data/train.jsonl --final-train data/train_augmented_v2.jsonl --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer_aug_v2 --epochs 3 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 1.2e-5 --fp16
python src/predict_transformer.py --model-dir artifacts_transformer_aug_v2 --test data/test.jsonl --out results_transformer_aug_v2.json
python data/tools/check_format.py results_transformer_aug_v2.json --test-jsonl data/test.jsonl
```
