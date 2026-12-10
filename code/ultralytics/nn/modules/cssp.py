"""Sequential spectral → spatial → spectral CSSP: Eqs. (6)–(10), (S17)–(S28)."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._common import check_feature


class CSSP(nn.Module):
    """Use the full H*W domain; chunk_size limits storage, not the modeled relations."""

    def __init__(self, c1: int, *, eps: float = 1e-6, chunk_size: int = 256):
        super().__init__()
        if c1 < 1 or eps <= 0 or chunk_size < 1:
            raise ValueError("CSSP requires positive channels, eps and chunk_size")
        self.channels, self.eps, self.chunk_size = c1, eps, chunk_size
        self.channel_gate = nn.Conv2d(c1, c1, 1)
        self.spatial_gate = nn.Conv2d(1, 1, 1)
        self.out_proj = nn.Conv2d(2 * c1, c1, 1)

    @staticmethod
    def _column_product(left, right, denom):
        # Also keep checkpoint recomputation in the accumulation dtype under AMP.
        with torch.autocast(device_type=left.device.type, enabled=False):
            return left @ ((left.transpose(1, 2) @ right) / denom).tanh()

    def _modulate(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=left.device.type, enabled=False):
            if left.dtype in (torch.float16, torch.bfloat16):
                left, right = left.float(), right.float()
            if right.shape[-1] <= self.chunk_size:
                relation = left.transpose(1, 2) @ right
                norm = torch.linalg.vector_norm(relation, dim=(-2, -1), keepdim=True)
                return left @ (relation / (norm + self.eps)).tanh()
            # ||L^T R||_F² = sum((L L^T) * (R R^T)); avoids a full (HW)² matrix.
            left_gram = left @ left.transpose(1, 2)
            right_gram = right @ right.transpose(1, 2)
            sq = (left_gram * right_gram).sum((-2, -1), keepdim=True)
            # A zero relation has zero norm and a finite zero norm subgradient.
            positive = sq > 0
            norm = torch.where(positive, torch.where(positive, sq, 1.0).sqrt(), 0.0)
            denom = norm + self.eps
            chunks = []
            for rg in right.split(self.chunk_size, dim=-1):
                if torch.is_grad_enabled() and (left.requires_grad or rg.requires_grad):
                    chunks.append(checkpoint(self._column_product, left, rg, denom, use_reentrant=False))
                else:
                    chunks.append(self._column_product(left, rg, denom))
            return torch.cat(chunks, dim=-1)

    def calibrate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reconstructed (updated spatial, updated spectral) features."""
        check_feature(x, self.channels, "CSSP")
        ec = self.channel_gate(x.mean((2, 3), keepdim=True)).sigmoid()  # S17–S18
        ac = self.spatial_gate(x.mean(1, keepdim=True)).sigmoid()  # S20–S21
        e, a = (x * ec).flatten(2), (x * ac).flatten(2)  # S19, S22
        if e.dtype in (torch.float16, torch.bfloat16):
            e, a = e.float(), a.float()
        a_hat = a + self._modulate(e, a)  # 6–7, S23–S24
        e_hat = e + self._modulate(a_hat, e)  # 8–9, S25–S26
        return a_hat.reshape_as(x).to(x.dtype), e_hat.reshape_as(x).to(x.dtype)  # S27

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_hat, e_hat = self.calibrate(x)
        return x + self.out_proj(torch.cat((a_hat, e_hat), dim=1))  # 10, S28
