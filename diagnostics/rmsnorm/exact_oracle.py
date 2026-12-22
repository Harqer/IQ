"""Exact finite RMSNorm output oracle; no floating-point square root.

For a nonnegative numerator a and squared denominator d, compare a^2 with
d*m^2 for each representable output midpoint m. Ties choose the even word.
All comparisons use exact rational arithmetic on the CPU.
"""
from fractions import Fraction
from functools import lru_cache
import math

import torch


@lru_cache(maxsize=None)
def value(word: int, bits: int, bias: int) -> Fraction:
    exponent = word >> bits
    significand = word & ((1 << bits) - 1)
    if exponent:
        significand += 1 << bits
    power = (exponent if exponent else 1) - bias - bits
    return (Fraction(significand << power) if power >= 0
            else Fraction(significand, 1 << -power))


@lru_cache(maxsize=None)
def midpoint(word: int, bits: int, bias: int, last: int) -> Fraction:
    a = value(word, bits, bias)
    if word == last:
        return a + (a - value(word - 1, bits, bias)) / 2
    return (a + value(word + 1, bits, bias)) / 2


def nearest_word(a: Fraction, d: Fraction, bits: int, bias: int) -> int:
    last = ((2 * bias + 1) << bits) - 1
    square = a * a
    lo, hi = 0, last + 1  # last+1 is the infinity word
    while lo < hi:
        mid = (lo + hi) // 2
        threshold = midpoint(mid, bits, bias, last)
        rhs = d * threshold * threshold
        if square < rhs or (square == rhs and mid % 2 == 0):
            hi = mid
        else:
            lo = mid + 1
    return lo | (0x8000 if a < 0 else 0)


def rmsnorm_exact(x: torch.Tensor, w: torch.Tensor | None,
                  eps: float) -> torch.Tensor:
    """Return exact RN-even BF16/FP16 for finite operands and positive eps."""
    if x.device.type != "cpu" or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("oracle requires CPU low-precision input")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon must be positive and finite")
    bits, bias = (7, 127) if x.dtype == torch.bfloat16 else (10, 15)
    width = x.shape[-1]
    scale = ([Fraction(1)] * width if w is None else
             [Fraction.from_float(v) for v in w.detach().double().tolist()])
    if len(scale) != width:
        raise ValueError("weight width mismatch")
    epsilon = Fraction.from_float(eps)
    rows = x.detach().reshape(-1, width).double().tolist()
    words = []
    for row in rows:
        r = [Fraction.from_float(v) for v in row]
        d = sum((v*v for v in r), Fraction(0)) / width + epsilon
        for a, b in zip(r, scale):
            word = nearest_word(a*b, d, bits, bias)
            words.append(word if word < 32768 else word - 65536)
    return torch.tensor(words, dtype=torch.int16).view(x.dtype).reshape(x.shape)
