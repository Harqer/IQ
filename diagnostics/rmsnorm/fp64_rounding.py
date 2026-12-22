"""Diagnostic binary64-to-BF16/FP16 nearest-even conversion via bit layout.

The normal/subnormal rounding decision is integer arithmetic. Never use the
FP32 cast as an intermediate. This diagnostic is not the production norm.
"""
import torch


def round_fp64(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.dtype != torch.float64 or dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("round_fp64 requires binary64 and a 16-bit float target")
    p, bias = (7, 127) if dtype == torch.bfloat16 else (10, 15)
    emin = 1 - bias
    infinity = (2 * bias + 1) << p
    b = x.contiguous().view(torch.int64)
    sign = ((b >> 63) & 1) << 15
    raw_e = (b >> 52) & 2047
    fraction = b & ((1 << 52) - 1)
    e = torch.where(raw_e == 0, -1022, raw_e - 1023)
    sig = fraction | ((raw_e != 0).to(torch.int64) << 52)
    shift = 52 - p + (emin - e).clamp(min=0)
    safe_shift = shift.clamp(max=62)
    unit = torch.ones_like(sig) << safe_shift
    top = sig >> safe_shift
    tail = sig & (unit - 1)
    half = unit >> 1
    rounded = top + ((tail > half) | ((tail == half) & ((top & 1) != 0))).to(torch.int64)
    rounded = torch.where(shift > 53, 0, rounded)
    base = (e.clamp(min=emin, max=bias) + bias - 1) << p
    word = base + rounded
    word = torch.where((e > bias) | (word >= infinity), infinity, word)
    special = infinity | torch.where(fraction != 0, 1 << (p - 1), 0)
    word = torch.where(raw_e == 2047, special, word)
    return (sign | word).to(torch.int16).view(dtype)


class ExactCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dtype):
        return round_fp64(value, dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad.double(), None


def cast_fp64(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return ExactCast.apply(x, dtype)
