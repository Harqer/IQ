from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor | None = None, *, eps: float = 1e-5
) -> torch.Tensor:
    """Native FP32 RMSNorm, preserving the caller's input/output dtype boundary."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        normalized = F.rms_norm(
            x.float(), (x.shape[-1],), None if weight is None else weight.float(), eps=eps
        )
    return normalized.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        if hidden_size <= 0 or eps <= 0:
            raise ValueError("hidden_size and eps must be positive")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, self.weight, eps=self.eps)


class HeadRMSNorm(nn.Module):
    """RMS normalization over the per-head feature dimension.

    The same learned scale is shared across tokens and attention heads. This is
    the normalization needed by IQ's Q/K and compressed-KV attention paths.
    """

    def __init__(self, head_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if head_dim <= 0 or eps <= 0:
            raise ValueError("head_dim and eps must be positive")
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.numel():
            raise ValueError(
                f"head RMSNorm expected final dimension {self.weight.numel()}, got {x.shape[-1]}"
            )
        return rms_norm_fp32(x, self.weight, eps=self.eps)


class UnweightedRMSNorm(nn.Module):
    """RMS normalization without a learned scale, used by V4 query heads."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, eps=self.eps)
