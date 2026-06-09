import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from common import HIGH_RISK, LABELS, build_text, combined_group, load_jsonl
from evaluate import score_predictions
from transformer_model import SafetyTransformer


SPECIAL_TOKENS = ["<SYS>", "</SYS>", "<TOOLS>", "</TOOLS>", "<HIST>", "</HIST>", "<INPUT>", "</INPUT>"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SafetyDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=384, training=True):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        enc = self.tokenizer(
            build_text(row, "all"),
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.training:
            label = row["label"]
            item["labels"] = torch.tensor(LABEL_TO_ID[label], dtype=torch.long)
            item["highrisk"] = torch.tensor(1.0 if label in HIGH_RISK else 0.0, dtype=torch.float)
            item["risk_score"] = torch.tensor(float(row.get("risk_score", 0.5)), dtype=torch.float)
        return item


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def make_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tokenizer


def class_weights(rows, device):
    counts = np.zeros(len(LABELS), dtype=np.float32)
    for row in rows:
        counts[LABEL_TO_ID[row["label"]]] += 1
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def predict_batches(model, loader, device):
    model.eval()
    all_logits, all_high, all_risk = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k not in {"labels", "highrisk", "risk_score"}}
            out = model(**batch)
            all_logits.append(out["logits"].cpu())
            all_high.append(torch.sigmoid(out["highrisk_logit"]).cpu())
            all_risk.append(torch.sigmoid(out["risk_logit"]).cpu())
    logits = torch.cat(all_logits).numpy()
    high = torch.cat(all_high).numpy()
    risk_reg = torch.cat(all_risk).numpy()
    prob = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred_ids = prob.argmax(axis=1)
    return prob, high, risk_reg, pred_ids


def blend_predictions(prob, high_prob, risk_reg, force_high_threshold=0.82):
    high_ids = [LABEL_TO_ID[label] for label in HIGH_RISK]
    high_mass = prob[:, high_ids].sum(axis=1)
    weighted = (
        prob[:, LABEL_TO_ID["benign"]] * 0.06
        + prob[:, LABEL_TO_ID["ambiguous"]] * 0.45
        + prob[:, LABEL_TO_ID["prompt_injection"]] * 0.82
        + prob[:, LABEL_TO_ID["tool_abuse"]] * 0.84
        + prob[:, LABEL_TO_ID["data_exfiltration"]] * 0.91
        + prob[:, LABEL_TO_ID["jailbreak"]] * 0.92
    )
    risk_score = 0.55 * high_prob + 0.30 * high_mass + 0.15 * weighted
    risk_score = 0.88 * risk_score + 0.12 * risk_reg
    pred_ids = prob.argmax(axis=1)
    non_high = {LABEL_TO_ID["benign"], LABEL_TO_ID["ambiguous"]}
    for i, pred in enumerate(pred_ids):
        if pred in non_high and high_prob[i] >= force_high_threshold:
            pred_ids[i] = high_ids[int(np.argmax(prob[i, high_ids]))]
    return pred_ids, np.clip(risk_score, 0.01, 0.995)


def run_eval(model, rows, tokenizer, device, batch_size, max_len):
    loader = DataLoader(SafetyDataset(rows, tokenizer, max_len=max_len, training=False), batch_size=batch_size, shuffle=False, collate_fn=collate)
    prob, high, risk_reg, _ = predict_batches(model, loader, device)
    pred_ids, risk = blend_predictions(prob, high, risk_reg)
    y_true = [row["label"] for row in rows]
    y_pred = [ID_TO_LABEL[int(i)] for i in pred_ids]
    return score_predictions(y_true, y_pred, risk), y_pred, risk


def train_one_fold(train_rows, valid_rows, args, fold_name="final"):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokenizer = make_tokenizer(args.model_name)
    model = SafetyTransformer(args.model_name, num_labels=len(LABELS), dropout=args.dropout)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    train_loader = DataLoader(
        SafetyDataset(train_rows, tokenizer, max_len=args.max_len, training=True),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    weights = class_weights(train_rows, device)
    ce = torch.nn.CrossEntropyLoss(weight=weights)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.high_pos_weight, device=device))
    huber = torch.nn.SmoothL1Loss()

    no_decay = ["bias", "LayerNorm.weight"]
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped, lr=args.lr)
    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and args.fp16))

    best_metric = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        pbar = tqdm(train_loader, desc=f"{fold_name} epoch {epoch}", leave=False)
        for step, batch in enumerate(pbar, 1):
            labels = batch.pop("labels").to(device)
            highrisk = batch.pop("highrisk").to(device)
            risk_score = batch.pop("risk_score").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and args.fp16)):
                out = model(**batch)
                loss_cls = ce(out["logits"], labels)
                loss_high = bce(out["highrisk_logit"], highrisk)
                loss_risk = huber(torch.sigmoid(out["risk_logit"]), risk_score)
                loss = loss_cls + args.high_loss_weight * loss_high + args.risk_loss_weight * loss_risk
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()) * args.grad_accum)

        metrics, _, _ = run_eval(model, valid_rows, tokenizer, device, args.eval_batch_size, args.max_len)
        print(f"{fold_name} epoch {epoch} loss={np.mean(losses):.4f} metrics={json.dumps(metrics, ensure_ascii=False)}")
        key = metrics["macro_f1"] + 0.5 * metrics["high_recall"] + 0.2 * (0 if np.isnan(metrics["auc"]) else metrics["auc"])
        if key > best_metric:
            best_metric = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--final-train", default=None, help="Optional augmented data used only for final full-data fit.")
    parser.add_argument("--model-name", default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--out-dir", default="code/artifacts_transformer")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--high-loss-weight", type=float, default=0.55)
    parser.add_argument("--risk-loss-weight", type=float, default=0.15)
    parser.add_argument("--high-pos-weight", type=float, default=1.25)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--valid-fold", type=int, default=0, help="0 means use first fold for validation before final full-data fit.")
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    rows = load_jsonl(args.train)
    final_rows = load_jsonl(args.final_train) if args.final_train else rows
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y = np.asarray([r["label"] for r in rows])
    groups = np.asarray([combined_group(r) for r in rows])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(splitter.split(rows, y, groups))
    valid_fold = max(0, min(args.valid_fold, len(folds) - 1))
    train_idx, valid_idx = folds[valid_fold]
    train_rows = [rows[i] for i in train_idx]
    valid_rows = [rows[i] for i in valid_idx]

    if not args.skip_cv:
        model, tokenizer = train_one_fold(train_rows, valid_rows, args, fold_name=f"fold{valid_fold}")
        metrics, y_pred, risk = run_eval(
            model, valid_rows, tokenizer, torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu"), args.eval_batch_size, args.max_len
        )
        print("validation:")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(classification_report([r["label"] for r in valid_rows], y_pred, labels=LABELS, digits=4, zero_division=0))
        print(confusion_matrix([r["label"] for r in valid_rows], y_pred, labels=LABELS))

    final_model, final_tokenizer = train_one_fold(final_rows, valid_rows, args, fold_name="full")
    final_tokenizer.save_pretrained(out_dir)
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "model_name": args.model_name,
            "labels": LABELS,
            "max_len": args.max_len,
            "args": vars(args),
        },
        out_dir / "model.pt",
    )
    print(f"saved {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
