import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from tqdm import tqdm

from models import create_model
from transforms import SimpleTransform


@dataclass
class TrainConfig:
    data_dir: str = "data"
    output_dir: str = "outputs/baseline"
    model_name: str = "small_cnn"
    pretrained: bool = False
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    seed: int = 42
    num_workers: int = 0
    label_smoothing: float = 0.1
    amp: bool = False
    mixup_alpha: float = 0.2
    debug_probe: bool = False
    data_parallel: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_labels(csv_path: Path) -> list[tuple[str, int]]:
    label_map_path = csv_path.parent / "label_map.json"
    with label_map_path.open("r", encoding="utf-8") as f:
        label_map: dict[str, int] = {name: idx for idx, name in enumerate(json.load(f)["labels"])}

    rows: list[tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["image"], label_map[row["label"]]))
    return rows


def stratified_split(labels: list[int], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        by_label.setdefault(label, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for indices in by_label.values():
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


class FlowerDataset(Dataset):
    def __init__(self, data_dir: Path, samples: list[tuple[str, int]], transform: SimpleTransform) -> None:
        self.image_dir = data_dir
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        file_name, label = self.samples[idx]
        with Image.open(self.image_dir / file_name) as image:
            tensor = self.transform(image)
        return tensor, torch.tensor(label, dtype=torch.long)


def mixup(images: torch.Tensor, labels: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    index = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1 - lam) * images[index]
    return mixed, labels, labels[index], lam


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    mixup_alpha: float = 0.0,
    amp: bool = False,
) -> tuple[float, float, int]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    skipped_steps = 0

    desc = "train" if is_train else "val"
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        if is_train and mixup_alpha > 0:
            images, labels_a, labels_b, lam = mixup(images, labels, mixup_alpha)

        try:
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                if is_train and mixup_alpha > 0:
                    loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
                else:
                    loss = criterion(logits, labels)
        except RuntimeError as err:
            if is_train and ("cudnn" in str(err).lower() or "cuda" in str(err).lower()):
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                pbar.set_postfix(loss="skip(runtime)")
                continue
            raise

        if not torch.isfinite(loss).item():
            skipped_steps += 1
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            pbar.set_postfix(loss="skip(nan/inf)")
            continue

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        if not (is_train and mixup_alpha > 0):
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

        pbar.set_postfix(loss=f"{total_loss / total:.3f}", skipped=skipped_steps)

    if total == 0:
        return float("nan"), float("nan"), skipped_steps
    return total_loss / total, total_correct / total, skipped_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=TrainConfig.data_dir)
    parser.add_argument("--output-dir", default=TrainConfig.output_dir)
    parser.add_argument("--model-name", default=TrainConfig.model_name)
    parser.add_argument("--pretrained", action="store_true", default=TrainConfig.pretrained)
    parser.add_argument("--image-size", type=int, default=TrainConfig.image_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--val-ratio", type=float, default=TrainConfig.val_ratio)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--amp", action="store_true", default=TrainConfig.amp)
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--mixup-alpha", type=float, default=TrainConfig.mixup_alpha)
    parser.add_argument("--debug-probe", action="store_true", default=TrainConfig.debug_probe)
    parser.add_argument("--data-parallel", action="store_true", default=TrainConfig.data_parallel)
    args = parser.parse_args()

    cfg = TrainConfig(**vars(args))
    set_seed(cfg.seed)
    print(f"[Init] cfg={cfg}", flush=True)

    data_dir = Path(cfg.data_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = read_labels(data_dir / "train.csv")
    print(f"[Data] loaded labels: {len(samples)}", flush=True)
    labels = [label for _, label in samples]
    num_classes = max(labels) + 1
    train_idx, val_idx = stratified_split(labels, cfg.val_ratio, cfg.seed)
    print(f"[Data] split train={len(train_idx)} val={len(val_idx)} classes={num_classes}", flush=True)

    train_dataset = FlowerDataset(data_dir, samples, SimpleTransform(cfg.image_size, train=True))
    val_dataset = FlowerDataset(data_dir, samples, SimpleTransform(cfg.image_size, train=False))
    train_loader = DataLoader(
        Subset(train_dataset, train_idx),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    print(
        f"[DataLoader] train_batches={len(train_loader)} val_batches={len(val_loader)} workers={cfg.num_workers}",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] torch.cuda.is_available={torch.cuda.is_available()} device={device}", flush=True)
    if torch.cuda.is_available():
        print(f"[Device] cuda_count={torch.cuda.device_count()}", flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"[Device] gpu[{i}]={torch.cuda.get_device_name(i)}", flush=True)

    print("[Model] creating model...", flush=True)
    model = create_model(cfg.model_name, num_classes=num_classes, pretrained=cfg.pretrained).to(device)
    print("[Model] model moved to device", flush=True)

    multi_gpu = cfg.data_parallel and torch.cuda.device_count() > 1
    if multi_gpu:
        print(f"[Model] use DataParallel on {torch.cuda.device_count()} GPUs", flush=True)
        model = nn.DataParallel(model)
    elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print("[Model] DataParallel disabled, using single GPU cuda:0", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp) if device.type == "cuda" else None
    if device.type == "cuda":
        if cfg.amp:
            print("AMP enabled (FP16 mixed precision)")
        else:
            print("AMP disabled (FP32 training)")
    if cfg.mixup_alpha > 0:
        print(f"Mixup alpha={cfg.mixup_alpha}")

    if cfg.debug_probe:
        print("[Probe] fetching first batch...", flush=True)
        probe_images, probe_labels = next(iter(train_loader))
        print(
            f"[Probe] first batch cpu images={tuple(probe_images.shape)} labels={tuple(probe_labels.shape)}",
            flush=True,
        )
        probe_images = probe_images.to(device)
        probe_labels = probe_labels.to(device)
        print("[Probe] batch moved to device", flush=True)
        with torch.no_grad():
            probe_logits = model(probe_images)
        print(f"[Probe] forward ok logits={tuple(probe_logits.shape)}", flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_acc = 0.0
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        print(f"[Epoch] start {epoch}/{cfg.epochs}", flush=True)
        train_loss, train_acc, train_skipped = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, cfg.mixup_alpha, cfg.amp
        )
        val_loss, val_acc, val_skipped = run_epoch(model, val_loader, criterion, device, amp=cfg.amp)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
            "train_skipped_steps": train_skipped,
            "val_skipped_steps": val_skipped,
        }
        history.append(row)
        elapsed = time.perf_counter() - t_start
        eta = (elapsed / epoch) * (cfg.epochs - epoch)
        print(
            f"epoch={epoch:03d}/{cfg.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"| skipped(train/val)={train_skipped}/{val_skipped} "
            f"| elapsed={elapsed:.0f}s eta={eta:.0f}s"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model": model.module.state_dict() if multi_gpu else model.state_dict(),
                    "model_name": cfg.model_name,
                    "num_classes": num_classes,
                    "config": asdict(cfg),
                    "best_val_acc": best_acc,
                },
                output_dir / "best.pt",
            )

    with (output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    print(f"best_val_acc={best_acc:.4f}")
    print(f"saved={output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
