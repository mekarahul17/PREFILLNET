from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from prefillnet_model import UNetInpaint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run PrefillNet inference (loads prefillnet.pth).")
    p.add_argument("--model", type=Path, default=Path("prefillnet.pth"), help="Trained weights path.")
    p.add_argument(
        "--image",
        type=Path,
        default=Path("assets/test_input.jpg"),
        help="Input image path. Mark hole pixels as pure red (255,0,0).",
    )
    p.add_argument("--output", type=Path, default=Path("inpainted_output.png"))
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--base-ch", type=int, default=48)
    return p.parse_args()


def main() -> int:
    a = parse_args()
    if not a.model.exists():
        raise FileNotFoundError(f"{a.model} not found. Train first to generate it.")
    if not a.image.exists():
        raise FileNotFoundError(f"{a.image} not found. Put your test image at assets/test_input.jpg.")

    if a.output.parent != Path("."):
        a.output.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetInpaint(base_ch=int(a.base_ch)).to(device)
    state = torch.load(a.model, map_location=device)
    model.load_state_dict(state)
    model.eval()

    img = Image.open(a.image).convert("RGB")
    img_np = np.asarray(img).astype(np.uint8)

    # Detect pure-red (or close to it) pixels as hole mask.
    r = img_np[:, :, 0].astype(np.int16)
    g = img_np[:, :, 1].astype(np.int16)
    b = img_np[:, :, 2].astype(np.int16)
    hole = (r >= 220) & (g <= 40) & (b <= 40)
    mask_np = hole.astype(np.uint8) * 255

    tfm = transforms.Compose(
        [
            transforms.Resize(a.img_size),
            transforms.CenterCrop(a.img_size),
            transforms.ToTensor(),
        ]
    )

    x = tfm(img)  # (3,H,W)
    mask_img = Image.fromarray(mask_np, mode="L")
    m = tfm(mask_img)[:1, :, :]  # (1,H,W) in [0,1]
    m = (m > 0.5).float()

    x = x.unsqueeze(0).to(device)
    m = m.unsqueeze(0).to(device)
    masked = x * (1.0 - m)
    inp = torch.cat([masked, m], dim=1)  # (1,4,H,W)

    print("Performing inpainting...")
    with torch.no_grad():
        pred = model(inp)
        out = pred * m + x * (1.0 - m)

    out_img = out.squeeze(0).clamp(0, 1).cpu()
    out_pil = transforms.ToPILImage()(out_img)
    out_pil.save(a.output)

    print(f"Inpainting complete. Result saved to {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
