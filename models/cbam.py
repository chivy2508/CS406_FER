"""Convolutional Block Attention Module: channel then spatial attention."""
import torch
from torch import nn


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("Channels and reduction must be positive.")
        hidden = max(channels // reduction, 1)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.maximum = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def mask(self, x):
        return torch.sigmoid(self.shared_mlp(self.avg(x)) + self.shared_mlp(self.maximum(x)))

    def forward(self, x):
        return x * self.mask(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Spatial kernel size must be positive and odd.")
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def mask(self, x):
        pooled = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return torch.sigmoid(self.conv(pooled))

    def forward(self, x):
        return x * self.mask(x)


class CBAM(nn.Module):
    """Preserves N,C,H,W. The returned masks are non-causal visual aids."""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward_with_masks(self, x):
        channel_mask = self.channel.mask(x)
        refined = x * channel_mask
        spatial_mask = self.spatial.mask(refined)
        return refined * spatial_mask, channel_mask, spatial_mask

    def forward(self, x):
        return self.forward_with_masks(x)[0]
