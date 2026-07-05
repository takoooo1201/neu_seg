from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Conv3d(in_channels, out_channels, 3, stride=2, padding=1)
        self.block = ResidualBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.down(x))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = nn.Conv3d(in_channels, out_channels, 1)
        self.block = ResidualBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = self.project(x)
        return self.block(torch.cat([x, skip], dim=1))


class AffinityUNet3D(nn.Module):
    """Predict foreground, same-instance affinities in +z/+y/+x and an
    optional contact-boundary channel.

    Output channel layout:
        0      foreground probability
        1:4    same-instance affinity for +z, +y, +x
        4      contact-boundary probability (only when ``predict_boundary``)
    """

    def __init__(
        self,
        base_channels: int = 16,
        dropout: float = 0.1,
        predict_boundary: bool = False,
        affinity_offsets: list[list[int]] | None = None,
        boundary_head_kernel: int = 1,
    ) -> None:
        super().__init__()
        c = base_channels
        if affinity_offsets is None:
            affinity_offsets = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.affinity_offsets = [tuple(int(v) for v in offset) for offset in affinity_offsets]
        self.num_affinities = len(self.affinity_offsets)
        self.predict_boundary = predict_boundary
        self.boundary_head_kernel = boundary_head_kernel
        self.out_channels = 1 + self.num_affinities + (1 if predict_boundary else 0)
        self.stem = ResidualBlock(1, c)
        self.down1 = DownBlock(c, 2 * c)
        self.down2 = DownBlock(2 * c, 4 * c)
        self.down3 = DownBlock(4 * c, 8 * c)
        self.bottleneck = nn.Sequential(
            ResidualBlock(8 * c, 8 * c),
            nn.Dropout3d(dropout),
        )
        self.up2 = UpBlock(8 * c, 4 * c, 4 * c)
        self.up1 = UpBlock(4 * c, 2 * c, 2 * c)
        self.up0 = UpBlock(2 * c, c, c)
        if predict_boundary and boundary_head_kernel > 1:
            # Detecting "a different instance is nearby" needs spatial context, so
            # the contact-boundary channel gets its own conv head with a
            # neighbourhood kernel + nonlinearity, while foreground and the affinities
            # keep the per-voxel 1x1 head.
            self.head = nn.Conv3d(c, 1 + self.num_affinities, 1)
            padding = boundary_head_kernel // 2
            self.boundary_head: nn.Module | None = nn.Sequential(
                nn.Conv3d(c, c, boundary_head_kernel, padding=padding, bias=False),
                nn.GroupNorm(_groups(c), c),
                nn.SiLU(inplace=True),
                nn.Conv3d(c, 1, 1),
            )
        else:
            self.head = nn.Conv3d(c, self.out_channels, 1)
            self.boundary_head = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.bottleneck(self.down3(x2))
        x = self.up2(x3, x2)
        x = self.up1(x, x1)
        x = self.up0(x, x0)
        if self.boundary_head is not None:
            return torch.cat([self.head(x), self.boundary_head(x)], dim=1)
        return self.head(x)

