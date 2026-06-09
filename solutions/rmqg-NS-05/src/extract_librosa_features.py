import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


def stats(prefix, values):
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    out = {}
    for i, row in enumerate(arr):
        key = f"{prefix}_{i:02d}" if arr.shape[0] > 1 else prefix
        out[f"{key}_mean"] = float(np.mean(row))
        out[f"{key}_std"] = float(np.std(row))
        out[f"{key}_min"] = float(np.min(row))
        out[f"{key}_max"] = float(np.max(row))
        out[f"{key}_q25"] = float(np.quantile(row, 0.25))
        out[f"{key}_q75"] = float(np.quantile(row, 0.75))
    return out


def extract_one(path):
    y, sr = librosa.load(path, sr=16000, mono=True)
    if len(y) < sr:
        y = np.pad(y, (0, sr - len(y)))

    feats = {}
    feats["lib_duration"] = len(y) / sr
    feats["lib_rms_global"] = float(np.sqrt(np.mean(y * y)))
    feats["lib_abs_mean"] = float(np.mean(np.abs(y)))
    feats["lib_abs_std"] = float(np.std(np.abs(y)))
    feats["lib_peak"] = float(np.max(np.abs(y)))

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=1024, hop_length=256)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=1024, hop_length=256)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=1024, hop_length=256)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=1024, hop_length=256)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        fmin=40,
        fmax=8000,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    delta_mfcc = librosa.feature.delta(mfcc)

    for name, values in [
        ("lib_rms", rms),
        ("lib_zcr", zcr),
        ("lib_centroid", centroid),
        ("lib_bandwidth", bandwidth),
        ("lib_rolloff", rolloff),
        ("lib_flatness", flatness),
    ]:
        feats.update(stats(name, values))
    feats.update(stats("lib_contrast", contrast))
    feats.update(stats("lib_mfcc", mfcc))
    feats.update(stats("lib_dmfcc", delta_mfcc))
    feats.update(stats("lib_logmel", logmel))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    feats.update(stats("lib_onset", onset_env))
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=256)
    feats["lib_tempo"] = float(tempo[0]) if len(tempo) else 0.0

    # Short events can disappear in whole-clip averages; add coarse temporal slices.
    n_segments = 6
    for seg_idx, segment in enumerate(np.array_split(y, n_segments)):
        if len(segment) < 512:
            continue
        seg_prefix = f"seg{seg_idx}"
        seg_rms = librosa.feature.rms(y=segment, frame_length=512, hop_length=256)[0]
        seg_zcr = librosa.feature.zero_crossing_rate(segment, frame_length=512, hop_length=256)[0]
        seg_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr, n_fft=512, hop_length=256)[0]
        seg_mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=8, n_fft=512, hop_length=256)
        seg_mel = librosa.feature.melspectrogram(
            y=segment,
            sr=sr,
            n_fft=512,
            hop_length=256,
            n_mels=24,
            fmin=40,
            fmax=8000,
            power=2.0,
        )
        seg_logmel = librosa.power_to_db(seg_mel, ref=np.max)
        feats.update(stats(f"{seg_prefix}_rms", seg_rms))
        feats.update(stats(f"{seg_prefix}_zcr", seg_zcr))
        feats.update(stats(f"{seg_prefix}_centroid", seg_centroid))
        feats.update(stats(f"{seg_prefix}_mfcc", seg_mfcc))
        feats.update(stats(f"{seg_prefix}_logmel", seg_logmel))
    return feats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    df = pd.read_csv(args.csv)
    rows = []
    for i, row in df.iterrows():
        audio_path = data_root / row["audio"]
        feats = extract_one(audio_path)
        rows.append({"id": row["id"], **feats})
        if (i + 1) % 100 == 0:
            print(f"extracted {i + 1}/{len(df)}")
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
