"""Variant modules for reviewers' mechanism controls.

WTGLFIBlockSobel : WT-GLFI with the Haar high-pass replaced by a Sobel operator.
BFG_Fuse_Shared  : BFG-Fuse with a single shared gate instead of two independent gates.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bfg_fuse import BFG_Fuse
from .cssp import CSSP
from .wt_glfi import WTGLFIBlock


class SobelHP2D(nn.Module):
    """Sobel high-pass producing (low, grad_x, grad_y, grad_xy) at half resolution."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        ky = kx.t()
        self.register_buffer("kx", kx.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("ky", ky.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("kl", torch.ones(1, 1, 3, 3) / 9.0, persistent=False)

    def forward(self, x):
        c = x.shape[1]
        kx = self.kx.expand(c, 1, 3, 3)
        ky = self.ky.expand(c, 1, 3, 3)
        kl = self.kl.expand(c, 1, 3, 3)
        ll = F.conv2d(x, kl, stride=2, padding=1, groups=c)
        gx = F.conv2d(x, kx, stride=2, padding=1, groups=c)
        gy = F.conv2d(x, ky, stride=2, padding=1, groups=c)
        return ll, gx, gy, gx + gy


class WTGLFIBlockSobel(WTGLFIBlock):
    """Same as WTGLFIBlock but with a Sobel high-pass instead of Haar wavelets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dwt = SobelHP2D()


class BFG_Fuse_Shared(BFG_Fuse):
    """Same parameters as BFG_Fuse, but one shared gate drives both directions."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_fuse(x)
        rgb_raw, ms_raw = torch.chunk(x, 2, dim=1)
        rgb = self.rgb_proj(rgb_raw)
        ms = self.ms_proj(ms_raw)
        coactivation = rgb * ms
        difference = torch.abs(rgb - ms)
        gates = self.reliability(torch.cat([rgb, ms, coactivation, difference], dim=1))
        gates = torch.sigmoid(gates).view(gates.shape[0], 2, self.channels, gates.shape[2], gates.shape[3])
        shared = gates.mean(dim=1).unsqueeze(1).squeeze(1)
        rgb_from_ms = shared * ms
        ms_from_rgb = shared * rgb
        residual = self.residual_fuse(torch.cat([rgb_from_ms, ms_from_rgb, coactivation, difference], dim=1))
        return base + self.scale() * residual


class CSSP_Sequential(CSSP):
    """Same parameters as CSSP, but the spatial gate reads the channel-calibrated map."""

    def forward(self, x):
        scale = self.scale()
        channel = torch.tanh(self.channel_gate(x))
        cal = x * (1.0 + scale * channel)
        stats = torch.cat([cal.mean(dim=1, keepdim=True), torch.amax(cal, dim=1, keepdim=True)], dim=1)
        spatial = torch.tanh(self.spatial_gate(stats))
        calibrated = cal * (1.0 + scale * spatial)
        local = self.local_context(x)
        residual = self.fuse(torch.cat([calibrated, local, calibrated - x], dim=1))
        return x + residual
