import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from transformers import ASTFeatureExtractor, ASTModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="MIT/ast-finetuned-audioset-10-10-0.4593")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit).copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = ASTFeatureExtractor.from_pretrained(args.model)
    model = ASTModel.from_pretrained(args.model).to(device)
    model.eval()

    rows = []
    for start in range(0, len(df), args.batch_size):
        batch = df.iloc[start : start + args.batch_size]
        waves = []
        for _, row in batch.iterrows():
            y, _ = librosa.load(data_root / row["audio"], sr=16000, mono=True)
            waves.append(y)

        inputs = extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float32)

        for sid, vec in zip(batch["id"], emb):
            item = {"id": sid}
            item.update({f"ast_{i:03d}": float(x) for i, x in enumerate(vec)})
            rows.append(item)
        print(f"embedded {min(start + args.batch_size, len(df))}/{len(df)}")

    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
