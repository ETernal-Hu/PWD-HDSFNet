import math

import torch
from torch import nn
from torch.nn import functional as F


def check_feature(x: torch.Tensor, channels: int, name: str) -> None:
    if x.ndim != 4 or x.shape[1] != channels or min(x.shape[-2:]) < 1:
        raise ValueError(f"{name} expects nonempty [B, {channels}, H, W], got {tuple(x.shape)}")


def reflect_to_multiple(x: torch.Tensor, n: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    ph, pw = (-h) % n, (-w) % n
    if ph >= h or pw >= w:
        raise ValueError(f"reflection padding to multiples of {n} needs a larger input than {(h, w)}")
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x


def conv_bn_silu(c1: int, c2: int, k: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c1, c2, k, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(c2),
        nn.SiLU(),
    )


class ResidualScale(nn.Module):
    """0.5 tanh(a), initialized via the inverse for the specified effective value."""

    def __init__(self, initial: float):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(math.atanh(2.0 * initial)))

    def forward(self) -> torch.Tensor:
        return 0.5 * self.raw.tanh()


class HaarDWT2D(nn.Module):
    """Non-learnable LL, LH, HL and HH filters (S3), in that order."""

    def __init__(self):
        super().__init__()
        low = torch.tensor([1.0, 1.0]) / math.sqrt(2)
        high = torch.tensor([-1.0, 1.0]) / math.sqrt(2)
        filters = torch.stack([torch.outer(a, b) for a in (low, high) for b in (low, high)])
        self.register_buffer("filters", filters.unsqueeze(1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        channels = x.shape[1]
        padded = reflect_to_multiple(x, 2)
        filters = self.filters.to(x).repeat(channels, 1, 1, 1)
        y = F.conv2d(padded, filters, stride=2, groups=channels).unflatten(1, (channels, 4))
        return y.unbind(2)
