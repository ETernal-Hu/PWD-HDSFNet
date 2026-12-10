"""Relation-conditioned directional gates: Eqs. (11)–(17), (S30)–(S41)."""

import torch
from torch import nn
from torch.nn import functional as F

from ._common import check_feature


class BFG_Fuse(nn.Module):
    """Take concatenated RGB then MS [B, 2C, H, W]; return [B, C, H, W]."""

    def __init__(self, c2: int):
        super().__init__()
        if c2 < 1:
            raise ValueError("BFG-Fuse needs a positive per-modality width")
        self.channels = c2
        self.rgb_proj = nn.Conv2d(c2, c2, 1)
        self.ms_proj = nn.Conv2d(c2, c2, 1)
        self.context_in = nn.Conv2d(4 * c2, c2, 1)
        self.context_dw = nn.Conv2d(c2, c2, 3, padding=1, groups=c2)
        self.gate_proj = nn.Conv2d(c2, 2 * c2, 1)
        self.out_proj = nn.Conv2d(2 * c2, c2, 1)

    def transfer(self, rgb: torch.Tensor, ms: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return updated RGB, updated MS, MS→RGB gate, RGB→MS gate."""
        check_feature(rgb, self.channels, "BFG-Fuse RGB")
        check_feature(ms, self.channels, "BFG-Fuse MS")
        if rgb.shape != ms.shape:
            raise ValueError("BFG-Fuse modalities must share a spatial grid and tensor shape")
        zr, zm = self.rgb_proj(rgb), self.ms_proj(ms)  # 11, S30
        cat = torch.cat((zr, zm, zr * zm, (zr - zm).abs()), dim=1)  # 12–13, S31–S33
        ctx = self.context_dw(F.gelu(self.context_in(cat)))  # 14, S34
        g_ms_rgb, g_rgb_ms = self.gate_proj(ctx).sigmoid().chunk(2, dim=1)  # 15, S35–S37
        return rgb + g_ms_rgb * zm, ms + g_rgb_ms * zr, g_ms_rgb, g_rgb_ms  # 16–17, S38–S39

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        check_feature(x, 2 * self.channels, "BFG-Fuse")
        y_rgb, y_ms, _, _ = self.transfer(*x.chunk(2, dim=1))
        return self.out_proj(torch.cat((y_rgb, y_ms), dim=1))  # S40–S41
