"""Three-stream WT-GLFI: Eqs. (1)–(5) and (S1)–(S16)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ._common import HaarDWT2D, ResidualScale, check_feature, conv_bn_silu, reflect_to_multiple


class _Encoder(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        x = x + self.attn(z, z, z, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class _PatchContext(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        heads = next(h for h in (4, 2, 1) if dim % h == 0)
        self.blocks = nn.Sequential(*[_Encoder(dim, heads) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, h, w = x.shape
        z = reflect_to_multiple(x, 2)
        hp, wp = z.shape[-2] // 2, z.shape[-1] // 2
        # Four within-patch positions; each attends across all patches (S9–S10).
        tokens = z.reshape(b, d, hp, 2, wp, 2).permute(0, 3, 5, 2, 4, 1)
        tokens = self.blocks(tokens.reshape(b * 4, hp * wp, d))
        z = tokens.reshape(b, 2, 2, hp, wp, d).permute(0, 5, 3, 1, 4, 2)
        return z.reshape(b, d, hp * 2, wp * 2)[..., :h, :w]


class WTGLFIBlock(nn.Module):
    """Transform [B, c1, H, W] into [B, c2, H, W], with H,W >= 2."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        if c1 < 1 or c2 < 3:
            raise ValueError("WT-GLFI needs a positive input width and three nonempty output streams")
        self.input_channels = c1
        cg = min(max(1, round(0.4 * c2)), c2 - 2)
        cl = min(max(1, round(0.4 * c2)), c2 - cg - 1)
        self.split_sizes = (cg, cl, c2 - cg - cl)
        d = 8 * math.ceil(max(8, cg / 2) / 8)  # S7

        self.base = nn.Sequential(conv_bn_silu(c1, c2), conv_bn_silu(c2, c2, 3, c2), conv_bn_silu(c2, c2))
        self.dwt = HaarDWT2D()
        self.energy_gate = nn.Sequential(conv_bn_silu(cg, cg), nn.Conv2d(cg, cg, 1), nn.Sigmoid())
        self.hf_project = conv_bn_silu(3 * cg, d)
        self.global_project = conv_bn_silu(cg, d)
        self.context = _PatchContext(d)
        self.global_fuse = conv_bn_silu(d, d, 3)
        self.global_out = conv_bn_silu(d, cg)
        self.local = nn.Sequential(
            nn.Conv2d(cl, cl, 3, padding=1, groups=cl, bias=False),
            nn.Conv2d(cl, cl, 1, bias=False),
            nn.BatchNorm2d(cl),
            nn.SiLU(),
        )
        self.tri_fuse = nn.Sequential(
            *conv_bn_silu(c2, c2),
            nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False),
            nn.BatchNorm2d(c2),
        )
        nn.init.constant_(self.tri_fuse[-1].weight, 0.02)
        nn.init.zeros_(self.tri_fuse[-1].bias)
        self.eta_w, self.eta_g, self.eta_l, self.eta_f = map(ResidualScale, (0.05, 0.10, 0.10, 0.08))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        check_feature(x, self.input_channels, "WT-GLFI")
        base = self.base(x)  # S1
        xg, xl, xid = base.split(self.split_sizes, dim=1)  # S2
        ll, lh, hl, hh = self.dwt(xg)  # 1, S3
        work = torch.float32 if ll.dtype in (torch.float16, torch.bfloat16) else ll.dtype
        energy = (lh.to(work).square() + hl.to(work).square() + hh.to(work).square() + 1e-6).sqrt()
        relative = torch.log1p(energy / (ll.detach().to(work).abs() + 1e-3)).clamp(0.0, 3.0)  # 2, S4–S5
        gate = self.energy_gate(relative.to(xg.dtype))  # S6
        weighted = torch.cat((lh, hl, hh), dim=1) * gate.repeat(1, 3, 1, 1)
        hf = F.interpolate(self.hf_project(weighted), size=xg.shape[-2:], mode="bilinear", align_corners=False)
        proj = self.global_project(xg)
        trans = self.context(proj + self.eta_w() * hf)  # 3, S8–S10
        g = xg + self.eta_g() * self.global_out(self.global_fuse(trans + hf) + proj)  # S11–S12
        l = xl + self.eta_l() * self.local(xl)  # S13
        return base + self.eta_f() * self.tri_fuse(torch.cat((g, l, xid), dim=1))  # 4–5, S14–S16
