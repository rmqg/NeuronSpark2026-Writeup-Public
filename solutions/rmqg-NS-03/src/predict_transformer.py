import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from common import dump_results, load_jsonl
from train_transformer import ID_TO_LABEL, SafetyDataset, blend_predictions, collate
from transformer_model import SafetyTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="code/artifacts_transformer")
    parser.add_argument("--test", default="data/test.jsonl")
    parser.add_argument("--out", default="results_transformer.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    ckpt = torch.load(model_dir / "model.pt", map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = SafetyTransformer(ckpt["model_name"], num_labels=len(ckpt["labels"]))
    model.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device)
    model.eval()

    rows = load_jsonl(args.test)
    loader = DataLoader(
        SafetyDataset(rows, tokenizer, max_len=int(ckpt["max_len"]), training=False),
        batch_size=args.batch_size,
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
    prob = np.concatenate(probs)
    high = np.concatenate(highs)
    reg = np.concatenate(regs)
    pred_ids, risk = blend_predictions(prob, high, reg)
    results = [
        {"id": row["id"], "label": ID_TO_LABEL[int(label_id)], "risk_score": round(float(score), 6)}
        for row, label_id, score in zip(rows, pred_ids, risk)
    ]
    dump_results(results, args.out)
    print(f"wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
