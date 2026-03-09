from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageFolderFlat(Dataset):
    """
    Loads images from a directory recursively.
    Expects a folder that contains images (jpg/png/webp/bmp).
    """

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, images_dir: Path, transform) -> None:
        self.images_dir = images_dir
        self.transform = transform
        self.paths = sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in self.exts])
        if not self.paths:
            raise FileNotFoundError(
                f"No images found under: {images_dir}\n"
                "Put an image dataset there (see datasets/README.md)."
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img)


def random_rect_mask(
    batch: int,
    height: int,
    width: int,
    min_frac: float = 0.15,
    max_frac: float = 0.45,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Returns mask tensor of shape (B, 1, H, W) with 1=hole.
    """
    mask = torch.zeros((batch, 1, height, width), dtype=torch.float32, device=device)
    for i in range(batch):
        fh = random.uniform(min_frac, max_frac)
        fw = random.uniform(min_frac, max_frac)
        rh = max(1, int(height * fh))
        rw = max(1, int(width * fw))
        y0 = random.randint(0, max(0, height - rh))
        x0 = random.randint(0, max(0, width - rw))
        mask[i, 0, y0 : y0 + rh, x0 : x0 + rw] = 1.0
    return mask

