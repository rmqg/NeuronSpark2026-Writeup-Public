from __future__ import annotations

from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        channels = [3, 32, 64, 128, 256]
        blocks: list[nn.Module] = []
        for in_ch, out_ch in zip(channels, channels[1:]):
            blocks.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def create_model(model_name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if model_name == "small_cnn":
        return SmallCNN(num_classes=num_classes)

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "非 small_cnn 模型需要安装 timm。请先运行 `pip install -r requirements.txt`，"
            "或改用 `--model-name small_cnn`。"
        ) from exc

    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
