"""Attention-weighted fusion control for the fusion-rule comparison.

Identical tensor shape and parameter count to BFG_Fuse: the reliability head is
reused verbatim, but its two outputs are averaged into one weight map that is
applied to both branches instead of a separate gate per direction.
"""
import torch

from .bfg_fuse import BFG_Fuse


class AttnFuse(BFG_Fuse):
    """Spatial attention weighting of the two branches, same budget as BFG_Fuse."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_fuse(x)
        rgb_raw, ms_raw = torch.chunk(x, 2, dim=1)
        rgb = self.rgb_proj(rgb_raw)
        ms = self.ms_proj(ms_raw)
        coactivation = rgb * ms
        difference = torch.abs(rgb - ms)
        logits = self.reliability(torch.cat([rgb, ms, coactivation, difference], dim=1))
        weight = torch.sigmoid(logits).mean(dim=1, keepdim=True)
        weighted = rgb * weight + ms * (1.0 - weight)
        residual = self.residual_fuse(torch.cat([weighted, coactivation, difference,
                                                 weighted - rgb], dim=1))
        return base + self.scale() * residual
