import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models import create_model
from transforms import SimpleTransform


class TestDataset(Dataset):
    def __init__(self, data_dir: Path, samples: list[tuple[str, str]], transform: SimpleTransform | None = None) -> None:
        self.image_dir = data_dir
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample_id, image_path = self.samples[idx]
        image = Image.open(self.image_dir / image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample_id


def read_example(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [(row["id"], row["image"]) for row in csv.DictReader(f)]


def tta_batch_inference(model: torch.nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """批量 TTA：每张图做原图+水平翻转，拼接后一次前向，再拆开平均。"""
    images = images.to(device)  # [B, C, H, W]
    flipped = torch.flip(images, dims=[3])  # 沿宽度维做水平翻转
    batch = torch.cat([images, flipped], dim=0)  # [B*2, C, H, W]
    logits = model(batch)
    probs = F.softmax(logits, dim=1)  # [B*2, num_classes]
    probs = probs.view(2, images.size(0), -1).mean(dim=0)  # [B, num_classes]
    return probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="outputs/baseline/best.pt")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tta", action="store_true", help="启用测试时增强（原图+水平翻转取平均）")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = checkpoint.get("config", {})
    image_size = int(cfg.get("image_size", 224))
    model_name = checkpoint.get("model_name", cfg.get("model_name", "small_cnn"))
    num_classes = int(checkpoint["num_classes"])

    file_names = read_example(data_dir / "test.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(model_name, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    with (data_dir / "label_map.json").open("r", encoding="utf-8") as f:
        idx_to_label: list[str] = json.load(f)["labels"]

    predictions: dict[str, int] = {}

    if args.tta:
        print("TTA: 原图 + 水平翻转")
        transform = SimpleTransform(image_size, train=False)
        dataset = TestDataset(data_dir, file_names, transform=transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        with torch.no_grad():
            for images, names in loader:
                probs = tta_batch_inference(model, images, device)
                labels = probs.argmax(dim=1).cpu().tolist()
                for name, label in zip(names, labels):
                    predictions[name] = int(label)
    else:
        dataset = TestDataset(data_dir, file_names, transform=SimpleTransform(image_size, train=False))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        with torch.no_grad():
            for images, names in loader:
                images = images.to(device)
                logits = model(images)
                labels = logits.argmax(dim=1).cpu().tolist()
                for name, label in zip(names, labels):
                    predictions[name] = int(label)

    with Path(args.output).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label"])
        writer.writeheader()
        for sample_id, _ in file_names:
            writer.writerow({"id": sample_id, "label": idx_to_label[predictions[sample_id]]})

    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
