#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset

TOKEN_RE = re.compile(r"Cl|Br|Si|Na|Li|Mg|Ca|Al|@@?|\[[^\]]+\]|[A-Za-z]|\d|\(|\)|=|#|-|\+|\\\\|/|\.|:")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass
class Config:
    seed: int = 20260527
    max_len: int = 192
    emb_dim: int = 96
    channels: int = 192
    kernels: tuple[int, ...] = (3, 5, 7, 9)
    dropout: float = 0.20
    batch_size: int = 256
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4
    epochs: int = 40
    patience: int = 6
    folds: int = 5


class SmilesDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray | None = None) -> None:
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray | None]:
        if self.y is None:
            return self.x[index], None
        return self.x[index], self.y[index]


class CharCNNRegressor(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=cfg.emb_dim,
                    out_channels=cfg.channels,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in cfg.kernels
            ]
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Sequential(
            nn.Linear(cfg.channels * len(cfg.kernels), cfg.channels),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = torch.relu(conv(emb))
            pool_max = torch.max(h, dim=-1).values
            pool_avg = torch.mean(h, dim=-1)
            feats.append(pool_max + 0.5 * pool_avg)
        feat = torch.cat(feats, dim=-1)
        feat = self.drop(feat)
        pred = self.head(feat).squeeze(-1)
        return pred


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize(smiles: str) -> list[str]:
    toks = TOKEN_RE.findall(str(smiles))
    return toks if toks else list(str(smiles))


def build_vocab(smiles_list: Sequence[str]) -> Dict[str, int]:
    vocab: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for smi in smiles_list:
        for tok in tokenize(smi):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def encode_smiles(smiles_list: Sequence[str], vocab: Dict[str, int], max_len: int) -> np.ndarray:
    unk = vocab[UNK_TOKEN]
    arr = np.zeros((len(smiles_list), max_len), dtype=np.int64)
    for i, smi in enumerate(smiles_list):
        seq = [vocab.get(tok, unk) for tok in tokenize(smi)[:max_len]]
        arr[i, : len(seq)] = np.array(seq, dtype=np.int64)
    return arr


def read_train(train_csv: Path) -> tuple[list[str], list[str], np.ndarray]:
    rows = list(csv.DictReader(train_csv.open("r", encoding="utf-8-sig", newline="")))
    ids = [r["id"] for r in rows]
    smiles = [r["smiles"] for r in rows]
    y = np.array([float(r["target"]) for r in rows], dtype=np.float32)
    return ids, smiles, y


def read_test(test_csv: Path) -> tuple[list[str], list[str]]:
    rows = list(csv.DictReader(test_csv.open("r", encoding="utf-8-sig", newline="")))
    ids = [r["id"] for r in rows]
    smiles = [r["smiles"] for r in rows]
    return ids, smiles


def id_suffix(ids: Sequence[str]) -> np.ndarray:
    return np.array([int(re.search(r"(\d+)$", mid).group(1)) for mid in ids], dtype=np.int64)


def make_loader(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    ds = SmilesDataset(x, y)

    def collate(batch: list[tuple[np.ndarray, np.ndarray | None]]) -> tuple[torch.Tensor, torch.Tensor | None]:
        xb = torch.from_numpy(np.stack([b[0] for b in batch], axis=0)).long()
        if batch[0][1] is None:
            return xb, None
        yb = torch.from_numpy(np.array([b[1] for b in batch], dtype=np.float32))
        return xb, yb

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, y_mean: float, y_std: float) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            out = model(xb)
            pred = out.cpu().numpy() * y_std + y_mean
            preds.append(pred)
    return np.concatenate(preds, axis=0)


def train_one_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    y_mean = float(y_train.mean())
    y_std = float(y_train.std() + 1e-8)
    y_train_norm = (y_train - y_mean) / y_std

    train_loader = make_loader(x_train, y_train_norm, cfg.batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, cfg.batch_size, shuffle=False)
    test_loader = make_loader(x_test, None, cfg.batch_size, shuffle=False)

    vocab_size = int(max(x_train.max(), x_val.max(), x_test.max())) + 1
    model = CharCNNRegressor(vocab_size=vocab_size, cfg=cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.6, patience=2)
    criterion = nn.SmoothL1Loss(beta=0.5)

    best_score = float("inf")
    best_state = None
    bad_rounds = 0

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        total = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += float(loss.item()) * xb.size(0)
            total += xb.size(0)

        train_loss = running / max(1, total)
        val_pred = evaluate(model, val_loader, device, y_mean=y_mean, y_std=y_std)
        val_rmse = rmse(y_val, val_pred)
        val_spearman = float(spearmanr(y_val, val_pred).correlation)
        score = val_rmse - 0.45 * val_spearman
        scheduler.step(score)

        print(
            f"epoch={epoch+1:02d} train_loss={train_loss:.5f} "
            f"val_rmse={val_rmse:.5f} val_spearman={val_spearman:.5f} score={score:.5f}",
            flush=True,
        )

        if score + 1e-6 < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_rounds = 0
        else:
            bad_rounds += 1
            if bad_rounds >= cfg.patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    val_pred = evaluate(model, val_loader, device, y_mean=y_mean, y_std=y_std)
    test_pred = evaluate(model, test_loader, device, y_mean=y_mean, y_std=y_std)
    val_rmse = rmse(y_val, val_pred)
    val_spearman = float(spearmanr(y_val, val_pred).correlation)
    return val_pred, test_pred, val_rmse, val_spearman


def save_submission(ids: Sequence[str], pred: np.ndarray, csv_path: Path, zip_path: Path) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prediction"])
        for mid, v in zip(ids, pred):
            if not math.isfinite(float(v)):
                raise ValueError(f"Invalid prediction for {mid}: {v}")
            w.writerow([mid, f"{float(v):.9f}"])
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="results.csv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path("."))
    p.add_argument("--train-csv", type=Path, default=Path("2a9fa6fc-563a-43b9-b8bb-1301289bb22d/train.csv"))
    p.add_argument("--test-csv", type=Path, default=Path("2a9fa6fc-563a-43b9-b8bb-1301289bb22d/test.csv"))
    p.add_argument("--out-csv", type=Path, default=Path("results_seq_cnn.csv"))
    p.add_argument("--out-zip", type=Path, default=Path("NS-2026-04-answer-seq-cnn.zip"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--max-len", type=int, default=192)
    p.add_argument("--channels", type=int, default=192)
    p.add_argument("--emb-dim", type=int, default=96)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        max_len=args.max_len,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        channels=args.channels,
        emb_dim=args.emb_dim,
    )

    set_seed(cfg.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    base = args.base_dir.resolve()
    train_ids, train_smiles, y = read_train((base / args.train_csv).resolve())
    test_ids, test_smiles = read_test((base / args.test_csv).resolve())

    vocab = build_vocab(train_smiles + test_smiles)
    x_train = encode_smiles(train_smiles, vocab=vocab, max_len=cfg.max_len)
    x_test = encode_smiles(test_smiles, vocab=vocab, max_len=cfg.max_len)
    idx_num = id_suffix(train_ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} vocab={len(vocab)} train={x_train.shape} test={x_test.shape}", flush=True)

    oof = np.zeros_like(y)
    test_preds = []

    for fold in range(cfg.folds):
        val_idx = np.where(idx_num % cfg.folds == fold)[0]
        tr_idx = np.where(idx_num % cfg.folds != fold)[0]
        print(f"\\nfold={fold} train={len(tr_idx)} val={len(val_idx)}", flush=True)
        val_pred, test_pred, fr, fs = train_one_fold(
            x_train=x_train[tr_idx],
            y_train=y[tr_idx],
            x_val=x_train[val_idx],
            y_val=y[val_idx],
            x_test=x_test,
            cfg=cfg,
            device=device,
        )
        oof[val_idx] = val_pred
        test_preds.append(test_pred)
        print(f"fold={fold} done rmse={fr:.5f} spearman={fs:.5f}", flush=True)

    oof_rmse = rmse(y, oof)
    oof_spearman = float(spearmanr(y, oof).correlation)
    print(f"\\nOOF rmse={oof_rmse:.5f} spearman={oof_spearman:.5f}", flush=True)

    final_test = np.mean(np.vstack(test_preds), axis=0)
    out_csv = (base / args.out_csv).resolve()
    out_zip = (base / args.out_zip).resolve()
    save_submission(test_ids, final_test, out_csv, out_zip)
    print(f"saved_csv={out_csv}", flush=True)
    print(f"saved_zip={out_zip}", flush=True)


if __name__ == "__main__":
    main()
