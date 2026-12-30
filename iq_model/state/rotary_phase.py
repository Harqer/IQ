"""Mamba-3 data-dependent rotary phase in compensated binary32 half-turns.

The period is exactly two, so wrapping never introduces an approximation to
2*pi. Both words are carried across every prefill and decode boundary.
"""
from __future__ import annotations

import torch

from iq_model.norm import _two_product, _two_sum


def phase_center(hi: torch.Tensor, lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize a pair to [-1, 1), including boundaries in the low word."""
    hi, lo = _two_sum(torch.fmod(hi, 2.0), torch.fmod(lo, 2.0))
    # The reduced words can sum to nearly +/-4. Remove complete turns
    # before testing the pair's exact sign relative to the endpoints.
    hi = hi - (hi * 0.5).trunc() * 2.0
    hi, lo = _two_sum(hi, lo)
    return _center_reduced(hi, lo)


def _center_reduced(hi: torch.Tensor, lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    upper = (hi > 1.0) | ((hi == 1.0) & (lo >= 0.0))
    lower = (hi < -1.0) | ((hi == -1.0) & (lo < 0.0))
    correction = torch.where(upper, 2.0, torch.where(lower, -2.0, 0.0))
    return _two_sum(hi - correction, lo)


def rotary_increment(raw_angle: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the full product of the canonical FP32 tanh and time step."""
    hi, lo = _two_product(raw_angle.float().tanh(), dt.float())
    return phase_center(hi, lo)


def phase_advance(
    hi: torch.Tensor, lo: torch.Tensor, inc_hi: torch.Tensor, inc_lo: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    s, error = _two_sum(hi, inc_hi)
    h, l = _two_sum(s, (error + lo) + inc_lo)
    return _center_reduced(h, l)


def rotary_phase_prefix(
    initial: torch.Tensor, initial_low: torch.Tensor,
    increments: torch.Tensor, increments_low: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identical serial phase dependency for every tile and decode partition."""
    hi, lo = initial, initial_low
    highs: list[torch.Tensor] = []
    lows: list[torch.Tensor] = []
    for inc_hi, inc_lo in zip(increments.unbind(1), increments_low.unbind(1)):
        hi, lo = phase_advance(hi, lo, inc_hi, inc_lo)
        highs.append(hi)
        lows.append(lo)
    return torch.stack(highs, 1), torch.stack(lows, 1)


def phase_sincos(hi: torch.Tensor, lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate sin(pi*u), cos(pi*u) after exact quadrant reduction.

    Reduce to a quarter-half-turn before converting to radians; retain the
    multiplication residual and the low word of pi. Exact quadrants therefore
    give exact zeros and unit values, rather than FP32 pi-induced phase error.
    """
    quadrant = (2.0 * hi).round()
    rh, rl = _two_sum(hi - quadrant * 0.5, lo)
    pi_hi = torch.full_like(rh, 3.1415927410125732)
    radians, error = _two_product(rh, pi_hi)
    radians, residual = _two_sum(
        radians, (error + rh * -8.742278012618954e-8) + rl * pi_hi
    )
    c, s = radians.cos(), radians.sin()
    c, s = c - s * residual, s + c * residual
    q = quadrant.to(torch.int32) & 3
    return (
        torch.where(q == 0, c, torch.where(q == 1, -s, torch.where(q == 2, -c, s))),
        torch.where(q == 0, s, torch.where(q == 1, c, torch.where(q == 2, -s, -c))),
    )


def phase_difference(
    a: torch.Tensor, a_low: torch.Tensor, b: torch.Tensor, b_low: torch.Tensor,
) -> torch.Tensor:
    """Shortest signed angular difference, in radians, for parity checks."""
    hi, error = _two_sum(a, -b)
    hi, lo = phase_center(hi, (error + a_low) - b_low)
    # Keep the original radian tolerance; comparing half-turns against the
    # previous radian tolerance would silently weaken qualification.
    return hi * 3.141592653589793 + lo * 3.141592653589793
