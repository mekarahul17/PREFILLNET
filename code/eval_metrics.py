from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate image metrics (PSNR/MAE) (scaffold).")
    p.add_argument("--pred", type=Path, required=True, help="Predicted/inpainted image path.")
    p.add_argument("--gt", type=Path, required=True, help="Ground-truth image path.")
    return p.parse_args()


def load_rgb(p: Path) -> np.ndarray:
    img = Image.open(p).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(1.0) - 10.0 * math.log10(mse)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def main() -> int:
    args = parse_args()
    pred = load_rgb(args.pred)
    gt = load_rgb(args.gt)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred{pred.shape} vs gt{gt.shape}")

    print("Metrics")
    print(f"- PSNR: {psnr(pred, gt):.4f}")
    print(f"- MAE:  {mae(pred, gt):.6f}")
    print()
    print("NOTE: Add SSIM/LPIPS if you want (requirements include lpips).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
