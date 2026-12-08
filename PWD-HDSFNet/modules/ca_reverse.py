"""Reverse cascade control for CSSP: spatial gate first, spectral stats recomputed from the recalibrated map."""
import torch

from .cssp import CSSP


class CSSP_Reverse(CSSP):
    """Same parameters as CSSP, with the two gates applied in the reverse order."""

    def forward(self, x):
        scale = self.scale()
        stats = torch.cat([x.mean(dim=1, keepdim=True), torch.amax(x, dim=1, keepdim=True)], dim=1)
        spatial = torch.tanh(self.spatial_gate(stats))
        cal = x * (1.0 + scale * spatial)
        channel = torch.tanh(self.channel_gate(cal))
        calibrated = cal * (1.0 + scale * channel)
        local = self.local_context(x)
        residual = self.fuse(torch.cat([calibrated, local, calibrated - x], dim=1))
        return x + residual
