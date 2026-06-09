import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from common import dump_results, load_jsonl
from train_transformer import ID_TO_LABEL, SafetyDataset, blend_predictions, collate
from transformer_model import SafetyTransformer


def predict_one(model_dir, rows, batch_size, cpu):
    model_dir = Path(model_dir)
    ckpt = torch.load(model_dir / "model.pt", map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = SafetyTransformer(ckpt["model_name"], num_labels=len(ckpt["labels"]))
    model.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model.to(device)
    model.eval()

    loader = DataLoader(
        SafetyDataset(rows, tokenizer, max_len=int(ckpt["max_len"]), training=False),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    probs, highs, regs = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            probs.append(torch.softmax(out["logits"], dim=1).cpu().numpy())
            highs.append(torch.sigmoid(out["highrisk_logit"]).cpu().numpy())
            regs.append(torch.sigmoid(out["risk_logit"]).cpu().numpy())
    return np.concatenate(probs), np.concatenate(highs), np.concatenate(regs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dirs", nargs="+", required=True)
    parser.add_argument("--test", default="data/test.jsonl")
    parser.add_argument("--out", default="results_transformer_aug_ensemble.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rows = load_jsonl(args.test)
    all_probs, all_highs, all_regs = [], [], []
    for model_dir in args.model_dirs:
        prob, high, reg = predict_one(model_dir, rows, args.batch_size, args.cpu)
        all_probs.append(prob)
        all_highs.append(high)
        all_regs.append(reg)
        print(f"loaded predictions from {model_dir}")

    prob = np.mean(all_probs, axis=0)
    high = np.mean(all_highs, axis=0)
    reg = np.mean(all_regs, axis=0)
    pred_ids, risk = blend_predictions(prob, high, reg)
    results = [
        {"id": row["id"], "label": ID_TO_LABEL[int(label_id)], "risk_score": round(float(score), 6)}
        for row, label_id, score in zip(rows, pred_ids, risk)
    ]
    dump_results(results, args.out)
    print(f"wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
