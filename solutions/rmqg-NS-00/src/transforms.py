from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode, RandAugment


class SimpleTransform:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    def __init__(self, image_size: int, train: bool) -> None:
        self.image_size = image_size
        self.train = train
        self._transform = self._build_train() if train else self._build_val()

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self._transform(image)

    def _build_train(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.image_size, scale=(0.65, 1.0), interpolation=InterpolationMode.BILINEAR
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )

    def _build_val(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize(self.image_size, interpolation=InterpolationMode.BILINEAR),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )