"""PyTorch SiameseUNet architecture for xBD-style pre/post building damage classification."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SiameseUNet(nn.Module):
    """Lightweight Siamese U-Net for xBD-style 4-class pre/post building damage classification."""

    def __init__(self, num_classes: int = 4, base_ch: int = 16):
        super().__init__()
        self.enc1 = _ConvBlock(3, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.enc3 = _ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)

        self.up2 = nn.ConvTranspose2d(base_ch * 4 * 3, base_ch * 2, 2, stride=2)
        self.dec2 = _ConvBlock(base_ch * 2 + base_ch * 2 * 3, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = _ConvBlock(base_ch + base_ch * 3, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, 1)

    def _encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        return f1, f2, f3

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        a1, a2, a3 = self._encode(pre)
        b1, b2, b3 = self._encode(post)

        c3 = torch.cat([a3, b3, torch.abs(a3 - b3)], dim=1)
        c2 = torch.cat([a2, b2, torch.abs(a2 - b2)], dim=1)
        c1 = torch.cat([a1, b1, torch.abs(a1 - b1)], dim=1)

        d2 = self.up2(c3)
        if d2.shape[-2:] != c2.shape[-2:]:
            d2 = F.interpolate(d2, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, c2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != c1.shape[-2:]:
            d1 = F.interpolate(d1, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, c1], dim=1))
        return self.head(d1)
