"""TilNet: one small U-Net with two answers, a tissue map and two cell-center heatmaps."""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn


class _Up(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.block(torch.cat([x, skip], 1))


class TilNet(nn.Module):
    """Input: normalised RGB at 0.5 um/px, sides divisible by 32.

    Output at half resolution (1 um/px), 5 channels:
      0-2 tissue logits (epithelium, stroma, other)
      3   heatmap logit for TIL centers (lymphocytes and plasma cells)
      4   heatmap logit for the centers of all other nuclei
    """

    def __init__(self, backbone: str = "regnety_008.pycls_in1k", pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(backbone, features_only=True, pretrained=pretrained)
        c = self.encoder.feature_info.channels()  # strides 2, 4, 8, 16, 32
        self.up4 = _Up(c[4], c[3], 192)
        self.up3 = _Up(192, c[2], 96)
        self.up2 = _Up(96, c[1], 64)
        self.up1 = _Up(64, c[0], 48)
        self.tissue = nn.Conv2d(48, 3, 1)
        self.cells = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(48, 2, 1)
        )
        nn.init.constant_(self.cells[-1].bias, -4.0)  # start by predicting "no cell here"

    def forward(self, x):
        s2, s4, s8, s16, s32 = self.encoder(x)
        y = self.up1(self.up2(self.up3(self.up4(s32, s16), s8), s4), s2)
        return torch.cat([self.tissue(y), self.cells(y)], 1)
