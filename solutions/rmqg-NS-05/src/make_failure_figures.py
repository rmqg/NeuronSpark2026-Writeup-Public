from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from train_submit import (
    LABELS,
    evaluate,
    load_frame,
    make_features,
    model_factories,
    multilabel_matrix,
    postprocess,
    predict_proba_matrix,
    sample_f1,
    search_thresholds,
)


def label_text(row):
    return "|".join([LABELS[i] for i in np.where(row == 1)[0]])


def main():
    data_root = Path("data")
    out_dir = Path("writeup/screenshots/failure_cases")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_frame(data_root, "train")
    test_df = load_frame(data_root, "test")
    x_train, _ = make_features(train_df, test_df)
    y = multilabel_matrix(train_df["labels"])

    seed = 20260526
    folds = 5
    strat = train_df["labels"].astype(str)
    if strat.value_counts().min() >= folds:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(x_train, strat)
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = splitter.split(x_train)

    oof = np.zeros((len(train_df), len(LABELS)), dtype=np.float32)
    factories = model_factories(seed)
    for tr_idx, va_idx in splits:
        fold_probs = np.zeros((len(va_idx), len(LABELS)), dtype=np.float32)
        for _, model in factories:
            model.fit(x_train[tr_idx], y[tr_idx])
            fold_probs += predict_proba_matrix(model, x_train[va_idx]) / len(factories)
        oof[va_idx] = fold_probs

    thresholds, max_labels, _ = search_thresholds(y, oof)
    pred = postprocess(oof, thresholds, max_labels=max_labels)
    print("metrics", evaluate(y, pred))

    scores = []
    for idx, (yt, yp) in enumerate(zip(y, pred)):
        score = sample_f1(yt[None, :], yp[None, :])
        if score < 1.0:
            scores.append((score, idx))
    scores.sort()

    rows = []
    for rank, (_, idx) in enumerate(scores[:5], start=1):
        row = train_df.iloc[idx]
        audio_path = data_root / row["audio"]
        y_audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        mel = librosa.feature.melspectrogram(y=y_audio, sr=sr, n_fft=1024, hop_length=256, n_mels=64)
        logmel = librosa.power_to_db(mel, ref=np.max)

        fig, axes = plt.subplots(2, 1, figsize=(9, 5), constrained_layout=True)
        librosa.display.waveshow(y_audio, sr=sr, ax=axes[0])
        axes[0].set_title(
            f"{row['id']} true={row['labels']} pred={label_text(pred[idx])}",
            fontsize=10,
        )
        img = librosa.display.specshow(logmel, sr=sr, hop_length=256, x_axis="time", y_axis="mel", ax=axes[1])
        axes[1].set_title("log-mel spectrogram", fontsize=10)
        fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
        out_path = out_dir / f"failure_{rank}_{row['id']}.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        rows.append(
            {
                "rank": rank,
                "id": row["id"],
                "true": row["labels"],
                "pred": label_text(pred[idx]),
                "site": row["site"],
                "device": row["device"],
                "figure": str(out_path).replace("\\", "/"),
            }
        )

    pd.DataFrame(rows).to_csv(out_dir / "failure_cases.csv", index=False)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
