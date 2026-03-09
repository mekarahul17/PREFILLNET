from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Manual inpainting using OpenCV (Telea/NS).")
    p.add_argument("--image", type=Path, required=True, help="Input image path.")
    p.add_argument("--mask", type=Path, required=True, help="Mask path (white=hole).")
    p.add_argument("--method", choices=["telea", "ns"], default="telea")
    p.add_argument("--radius", type=float, default=3.0, help="Inpaint radius in pixels.")
    p.add_argument("--output", type=Path, default=Path("results/opencv_inpaint.png"))
    return p.parse_args()


def main() -> int:
    a = parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(a.image), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {a.image}")

    mask = cv2.imread(str(a.mask), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {a.mask}")

    mask_bin = (mask > 127).astype(np.uint8) * 255
    flags = cv2.INPAINT_TELEA if a.method == "telea" else cv2.INPAINT_NS
    out = cv2.inpaint(img, mask_bin, inpaintRadius=float(a.radius), flags=flags)
    ok = cv2.imwrite(str(a.output), out)
    if not ok:
        raise RuntimeError(f"Could not write output: {a.output}")

    print("OpenCV inpaint complete")
    print(f"- method: {a.method}")
    print(f"- output: {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
