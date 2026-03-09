from __future__ import annotations

import torch
import torch.nn as nn


def _conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNetInpaint(nn.Module):
    """
    Lightweight U-Net style inpainting network.

    Input: 4 channels (RGB + 1-channel hole mask where 1=missing)
    Output: 3 channels (RGB), sigmoid-bounded to [0, 1]
    """

    def __init__(self, base_ch: int = 64) -> None:
        super().__init__()
        b = base_ch

        self.enc1 = nn.Sequential(_conv(4, b), _conv(b, b))
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(_conv(b, b * 2), _conv(b * 2, b * 2))
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(_conv(b * 2, b * 4), _conv(b * 4, b * 4))
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = nn.Sequential(_conv(b * 4, b * 8), _conv(b * 8, b * 8))
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(_conv(b * 8, b * 16), _conv(b * 16, b * 16))

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, kernel_size=2, stride=2)
        self.dec4 = nn.Sequential(_conv(b * 16, b * 8), _conv(b * 8, b * 8))

        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(_conv(b * 8, b * 4), _conv(b * 4, b * 4))

        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(_conv(b * 4, b * 2), _conv(b * 2, b * 2))

        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(_conv(b * 2, b), _conv(b, b))

        self.out = nn.Conv2d(b, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        bn = self.bottleneck(self.pool4(e4))

        d4 = self.up4(bn)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.out(d1))

