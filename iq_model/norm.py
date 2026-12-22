from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _two_sum(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Error-free FP32 addition (assuming ordinary IEEE rounding)."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _split(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Truncate the low 12 fraction bits: each component has <=12 significant
    # bits, so their pairwise products fit within a binary32 significand.
    hi = (a.contiguous().view(torch.int32) & -4096).view(torch.float32)
    return hi, a - hi


def _two_product(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, (((ah * bh - p) + ah * bl) + al * bh) + al * bl


def _pair_mul(a: tuple[torch.Tensor, torch.Tensor],
              b: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    p, e = _two_product(a[0], b[0])
    return _two_sum(p, (e + a[0] * b[1]) + a[1] * b[0])


def _paired_sum(hi: torch.Tensor, lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Balanced compensation preserves the residual across the complete row.
    while hi.shape[-1] > 1:
        if hi.shape[-1] % 2:
            hi = F.pad(hi, (0, 1))
            lo = F.pad(lo, (0, 1))
        h, e = _two_sum(hi[..., ::2], hi[..., 1::2])
        hi, lo = _two_sum(h, (e + lo[..., ::2]) + lo[..., 1::2])
    return hi, lo


@torch.compiler.assume_constant_result
def _split_scalar(value: float) -> tuple[float, float]:
    # Split an immutable Python scalar into two float32 constants.
    mantissa, exponent = math.frexp(value)
    high = math.ldexp(round(mantissa * (1 << 24)), exponent - 24)
    return high, value - high


def _scalar_pair(value: float, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    high, low = _split_scalar(value)
    return torch.full_like(like, high), torch.full_like(like, low)


def _round_pair(hi: torch.Tensor, lo: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round a compensated value once, testing both adjacent output midpoints."""
    neg = torch.signbit(hi)
    h = hi.abs()
    l = torch.where(neg, -lo, lo)
    inf = 0x7f80 if dtype == torch.bfloat16 else 0x7c00
    # The native cast locates a candidate only; midpoint decisions below
    # retain the lost residual, including ties-to-even.
    word = h.to(dtype).contiguous().view(torch.int16).to(torch.int32) & 0x7fff
    word = word.clamp(max=inf)
    prev = (word - 1).clamp(min=0)
    nxt = (word + 1).clamp(max=inf)
    def value(bits: torch.Tensor) -> torch.Tensor:
        return bits.to(torch.int16).contiguous().view(dtype).float()
    center, below, above = value(word), value(prev), value(nxt)
    # Adjacent finite values' mean is exact in binary32 in the normal
    # activation range. Overflow uses a hypothetical next finite value.
    maxfinite = value(torch.full_like(word, inf - 1))
    penultimate = value(torch.full_like(word, inf - 2))
    overflow = maxfinite + (maxfinite - penultimate) * 0.5
    lower = torch.where(word == inf, overflow, center * 0.5 + below * 0.5)
    upper = torch.where(nxt == inf, overflow, center * 0.5 + above * 0.5)
    dl = (h - lower) + l
    du = (h - upper) + l
    odd = (word & 1) != 0
    word = torch.where((word > 0) & ((dl < 0) | ((dl == 0) & odd)), prev, word)
    word = torch.where(((du > 0) | ((du == 0) & odd)), nxt, word)
    code = word | (neg.to(torch.int32) << 15)
    rounded = code.to(torch.int16).contiguous().view(dtype)
    # Preserve nonfinite behavior of the native operation.
    return torch.where(torch.isfinite(hi), rounded, hi.to(dtype))


def _compensated_norm(x: torch.Tensor, weight: torch.Tensor | None,
                      eps: float) -> torch.Tensor:
    # Power-of-two row scaling avoids overflow in the squared activation sum.
    # The floor at sqrt(eps) also keeps the epsilon rescaling well-conditioned.
    xf = x.float()
    mx = xf.abs().amax(-1, keepdim=True).clamp_min(math.sqrt(eps))
    scale = (mx.contiguous().view(torch.int32) & 0x7f800000).view(torch.float32)
    xs = xf / scale
    ss = _paired_sum(*_two_product(xs, xs))
    mean = _pair_mul(ss, _scalar_pair(1.0 / x.shape[-1], ss[0]))
    eh, el = _scalar_pair(eps, mean[0])
    eh, el = (eh / scale) / scale, (el / scale) / scale
    sh, se = _two_sum(mean[0], eh)
    sh, sl = _two_sum(sh, se + mean[1] + el)
    # Newton correction of the reciprocal square root. A high/low
    # residual retains the information that an ordinary FP32 result loses.
    r = sh.rsqrt()
    rh, rl = _two_product(r, r)
    ph, pl = _pair_mul((sh, sl), (rh, rl))
    correction = ((1.0 - ph) - pl) * (r * 0.5)
    rh, rl = _two_sum(r, correction)
    yh, yl = _pair_mul((xs, torch.zeros_like(xs)), (rh, rl))
    if weight is not None:
        wf = weight.float().expand_as(xf)
        yh, yl = _pair_mul((yh, yl), (wf, torch.zeros_like(wf)))
    return _round_pair(yh, yl, x.dtype)


class _RoundedForward(torch.autograd.Function):
    """Like a floating-point cast, propagate the continuous RMSNorm gradient."""
    @staticmethod
    def forward(ctx, normalized, rounded):
        return rounded

    @staticmethod
    def backward(ctx, gradient):
        return gradient.float(), None


def rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor | None = None, *, eps: float = 1e-5
) -> torch.Tensor:
    """Canonical RMSNorm with compensated FP32 and one low-precision rounding.

    Keep the existing FP32 result and gradient contract for FP32 activations.
    For BF16/FP16, avoid double rounding without requiring device FP64.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        if x.dtype not in (torch.bfloat16, torch.float16):
            return F.rms_norm(x.float(), (x.shape[-1],),
                              None if weight is None else weight.float(), eps=eps).to(x.dtype)
        with torch.no_grad():
            rounded = _compensated_norm(x, weight, eps)
        if torch.is_grad_enabled() and (x.requires_grad or (weight is not None and weight.requires_grad)):
            normalized = F.rms_norm(x.float(), (x.shape[-1],),
                                    None if weight is None else weight.float(), eps=eps)
            return _RoundedForward.apply(normalized, rounded)
        return rounded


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
