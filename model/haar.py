"""多尺度 Haar 上下文。子带深度卷积参考 WTConv，许可见 README。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class HaarWaveletDepthwise(nn.Module):
    """Depthwise spatial convolution with a multilevel Haar branch."""

    def __init__(self, channels: int, levels: int = 2):
        super().__init__()
        self.channels = channels
        self.levels = levels
        low = torch.tensor([1.0, 1.0]) / math.sqrt(2.0)
        high = torch.tensor([-1.0, 1.0]) / math.sqrt(2.0)
        filters = torch.stack([
            torch.outer(low, low), torch.outer(low, high),
            torch.outer(high, low), torch.outer(high, high),
        ])[:, None].repeat(channels, 1, 1, 1)
        self.register_buffer("haar_filters", filters)
        self.base_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.base_scale = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.wavelet_convs = nn.ModuleList([
            nn.Conv2d(4 * channels, 4 * channels, 3, padding=1,
                      groups=4 * channels, bias=False)
            for _ in range(levels)
        ])
        self.wavelet_scales = nn.ParameterList([
            nn.Parameter(torch.full((1, 4 * channels, 1, 1), 0.1))
            for _ in range(levels)
        ])

    def analysis(self, x):
        batch, channels, height, width = x.shape
        if height % 2 or width % 2:
            x = F.pad(x, (0, width % 2, 0, height % 2))
        bands = F.conv2d(x, self.haar_filters, stride=2, groups=channels)
        return bands.reshape(batch, channels, 4, x.shape[-2] // 2, x.shape[-1] // 2)

    def synthesis(self, bands):
        batch, channels, _, height, width = bands.shape
        return F.conv_transpose2d(
            bands.reshape(batch, 4 * channels, height, width),
            self.haar_filters, stride=2, groups=channels,
        )

    def forward(self, x):
        result = self.base_scale * self.base_conv(x)
        processed_levels = []
        current = x
        for conv, scale in zip(self.wavelet_convs, self.wavelet_scales):
            shape = current.shape[-2:]
            bands = self.analysis(current)
            current = bands[:, :, 0]
            processed = (conv(bands.flatten(1, 2)) * scale).reshape_as(bands)
            processed_levels.append((processed, shape))
        restored_low = None
        for bands, shape in reversed(processed_levels):
            low = bands[:, :, 0]
            if restored_low is not None:
                low = low + restored_low
            combined = torch.cat((low[:, :, None], bands[:, :, 1:]), dim=2)
            restored_low = self.synthesis(combined)[..., :shape[0], :shape[1]]
        return result + restored_low
