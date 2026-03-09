from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from data_utils import ImageFolderFlat, random_rect_mask
from prefillnet_model import UNetInpaint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PrefillNet (simple U-Net baseline).")
    p.add_argument(
        "--images-dir",
        type=Path,
        default=Path("datasets/images"),
        help="Folder containing training images (scanned recursively).",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--steps-per-epoch", type=int, default=200, help="Limit steps/epoch for quick training.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-out", type=Path, default=Path("prefillnet.pth"))
    p.add_argument("--base-ch", type=int, default=48, help="Model width (smaller=faster).")
    return p.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> int:
    args = parse_args()
    _seed_everything(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    tfm = transforms.Compose(
        [
            transforms.Resize(args.img_size),
            transforms.CenterCrop(args.img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
    )
    ds = ImageFolderFlat(args.images_dir, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    model = UNetInpaint(base_ch=int(args.base_ch)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), betas=(0.5, 0.999))

    print("Starting training...")
    print(f"- device:      {device}")
    print(f"- images_dir:  {args.images_dir} ({len(ds)} images)")
    print(f"- epochs:      {args.epochs}")
    print(f"- batch_size:  {args.batch_size}")
    print(f"- img_size:    {args.img_size}")
    print(f"- steps/epoch: {args.steps_per_epoch}")
    print(f"- model_out:   {args.model_out}")

    model.train()
    for epoch in range(1, int(args.epochs) + 1):
        running = 0.0
        it = iter(dl)
        for step in range(1, int(args.steps_per_epoch) + 1):
            try:
                x = next(it)
            except StopIteration:
                it = iter(dl)
                x = next(it)

            x = x.to(device)  # (B,3,H,W) in [0,1]
            b, _, h, w = x.shape
            mask = random_rect_mask(b, h, w, device=device)  # (B,1,H,W), 1=hole
            masked = x * (1.0 - mask)
            inp = torch.cat([masked, mask], dim=1)  # (B,4,H,W)

            pred = model(inp)
            hole_l1 = F.l1_loss(pred * mask, x * mask)
            ctx_l1 = F.l1_loss(pred * (1.0 - mask), x * (1.0 - mask))
            loss = hole_l1 + 0.1 * ctx_l1

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            running += float(loss.item())
            if step % 25 == 0:
                print(f"Epoch {epoch} Step {step}/{args.steps_per_epoch} - loss: {running/25:.4f}")
                running = 0.0

    torch.save(model.state_dict(), args.model_out)
    print(f"Training finished! Model saved to {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
