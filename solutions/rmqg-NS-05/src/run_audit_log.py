import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import lightgbm
import librosa
import numpy
import pandas
import sklearn
import soundfile
import torch
import transformers


ROOT = Path(__file__).resolve().parent.parent.parent


def line(title=""):
    print("=" * 78)
    if title:
        print(title)
        print("=" * 78)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def run(cmd):
    print(f"$ {cmd}")
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(completed.stdout.rstrip())
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    os.chdir(ROOT)

    line("NS-2026-05 AUDIT / REPRODUCTION LOG")
    print("time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("cwd:", ROOT)
    print("os:", platform.platform())
    print("python:", platform.python_version())

    line("PACKAGE VERSIONS")
    print("numpy:", numpy.__version__)
    print("pandas:", pandas.__version__)
    print("sklearn:", sklearn.__version__)
    print("lightgbm:", lightgbm.__version__)
    print("librosa:", librosa.__version__)
    print("soundfile:", soundfile.__version__)
    print("torch:", torch.__version__)
    print("torch cuda runtime:", torch.version.cuda)
    print("torch cuda available:", torch.cuda.is_available())
    print("transformers:", transformers.__version__)

    line("GPU INFO")
    run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")

    line("INPUT DATA SUMMARY")
    train = pandas.read_csv("data/train.csv")
    test = pandas.read_csv("data/test.csv")
    print("train rows:", len(train))
    print("test rows:", len(test))
    print("train labels:")
    counts = {}
    for raw in train["labels"]:
        for label in str(raw).split("|"):
            counts[label] = counts.get(label, 0) + 1
    print(json.dumps(counts, indent=2, ensure_ascii=False))

    line("FEATURE FILES")
    for path in [
        "data/features/train_audio_features.csv",
        "data/features/test_audio_features.csv",
        "data/features/train_librosa_features.csv",
        "data/features/test_librosa_features.csv",
        "data/features/train_ast_features.csv",
        "data/features/test_ast_features.csv",
    ]:
        p = Path(path)
        print(f"{path}: exists={p.exists()} size={p.stat().st_size if p.exists() else 'NA'}")

    line("TRAINING / OOF / SUBMISSION GENERATION")
    run("python rmqg-NS-05\\src\\train_submit.py --data-root data --output results.csv")

    line("FORMAT CHECK")
    run("python data\\tools\\check_format.py results.csv --test-csv data\\test.csv --label-map data\\label_map.json")

    line("SUBMISSION ZIP CONTENTS")
    if not Path("NS-2026-05-answer.zip").exists():
        run("Compress-Archive -Path results.csv -DestinationPath NS-2026-05-answer.zip -Force")
    run("tar -tf NS-2026-05-answer.zip")

    line("SHA256 HASHES")
    for path in ["results.csv", "NS-2026-05-answer.zip", "NS-2026-05_Writeup.zip"]:
        p = Path(path)
        if p.exists():
            print(f"{path}: {sha256(p)}")
        else:
            print(f"{path}: MISSING")

    line("DONE")
    print("time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
