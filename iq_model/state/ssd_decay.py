"""Shared FP32 decay arithmetic for the Mamba-3 recurrent state.

The exponential-trapezoidal recurrence uses nonpositive log-decays.
A composite multiplier is represented by m * 2**(-48*s), with m
normal (or zero). Never materialize an unrepresentable product before
applying it to a finite state. The ordinary normal-alpha path retains
the native FP32 exponential and multiplication order.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..norm import _two_product, _two_sum

DecayFactors = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
CompensatedDecayFactors = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def affine_decay_normalize(mantissa: torch.Tensor, shift: torch.Tensor, *,
                           steps: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize nonzero mantissas to [2**-48, 1] using exact power-of-two shifts."""
    for _ in range(steps):
        small=(mantissa>0)&(mantissa<2.0**-48)
        mantissa=mantissa*torch.where(small,torch.full_like(mantissa,2.0**48),torch.ones_like(mantissa))
        shift=shift+small.to(torch.int32)
    return mantissa,shift


def affine_decay_factors(mantissa: torch.Tensor, shift: torch.Tensor) -> DecayFactors:
    """Use three normal FP32 factors, rather than a possibly underflowed product.

    For shift >= 6, |x| < 2**128 implies |x*m*2**-288| < 2**-160,
    below half the least binary32 subnormal. Zero is then the correct
    rounded result for every finite FP32 state.
    """
    one=torch.ones_like(mantissa)
    unit=torch.full_like(mantissa,2.0**-48)
    pair=torch.full_like(mantissa,2.0**-96)
    first=torch.where(shift>=6,torch.zeros_like(mantissa),
                      mantissa*torch.where(shift>0,unit,one))
    second=(shift-1).clamp(0,2)
    third=(shift-3).clamp(0,2)
    return (first,torch.where(second==0,one,torch.where(second==1,unit,pair)),
            torch.where(third==0,one,torch.where(third==1,unit,pair)))


def apply_decay_factors(factors: DecayFactors, x: torch.Tensor) -> torch.Tensor:
    """Apply the factors to x in order; do not multiply them together first."""
    first,second,third=factors
    return ((x*first)*second)*third


def affine_decay_apply(mantissa: torch.Tensor, shift: torch.Tensor,
                       x: torch.Tensor) -> torch.Tensor:
    return apply_decay_factors(affine_decay_factors(mantissa,shift),x)


def affine_decay_from_log(log_a: torch.Tensor) -> tuple[DecayFactors, torch.Tensor, torch.Tensor]:
    """Return individual decay factors and a normalized affine representation.

    Even a *single* exp(log_a) can underflow before multiplying a large
    finite state. Recover its scale directly from log_a below the normal
    FP32 range. The reduction uses 48*ln(2) = 33.25 + 0.02106466...:
    the first term is exactly representable, and its product by the
    small integer shift is exact. This avoids subtracting two
    independently rounded large logarithms.

    For log_a <= -200, exp(log_a)*max_fp32 is below half a subnormal.
    The finite-state result must round to zero. For ordinary nonzero
    normal alpha, retain the original native exp and its rounding.
    """
    raw=log_a.exp()
    m,shift=affine_decay_normalize(raw,torch.zeros_like(raw,dtype=torch.int32),steps=3)
    safe=log_a.clamp(min=-200.0,max=0.0)
    reduced_shift=(-safe/33.27106466687737).floor().to(torch.int32)
    sf=reduced_shift.to(torch.float32)
    residual=(safe+sf*33.25)+sf*0.02106466687737
    reduced_m=residual.exp()
    # At a range-reduction boundary, FP32 rounding can choose a neighboring
    # integer shift. Renormalize either direction; the represented value
    # is unchanged by this exact power-of-two adjustment.
    oversized=reduced_m>1.0
    reduced_m=reduced_m*torch.where(oversized,torch.full_like(reduced_m,2.0**-48),torch.ones_like(reduced_m))
    reduced_shift=reduced_shift-oversized.to(torch.int32)
    reduced_m,reduced_shift=affine_decay_normalize(reduced_m,reduced_shift)
    reduced_m=torch.where(log_a<=-200.0,torch.zeros_like(reduced_m),reduced_m)
    extreme=raw<torch.finfo(torch.float32).tiny
    m=torch.where(extreme,reduced_m,m)
    shift=torch.where(extreme,reduced_shift,shift)
    f,g,h=affine_decay_factors(m,shift)
    one=torch.ones_like(raw)
    return (torch.where(extreme,f,raw),torch.where(extreme,g,one),torch.where(extreme,h,one)),m,shift


def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """Positive C1 map with derivative one at the join, including x=0."""
    return torch.where(x >= 0, 1 + x, (1 - x.clamp_max(0)).reciprocal())


def canonical_softplus(x: torch.Tensor) -> torch.Tensor:
    """Evaluate independent FP32 logits without shape-dependent SIMD tails.

    Pad to a full 64-lane block; discarded lanes cannot influence a
    pointwise activation. Production N=64 already has this geometry.
    """
    flat=x.float().reshape(-1)
    pad=(-flat.numel())%64
    if pad:
        flat=F.pad(flat,(0,pad))
    return F.softplus(flat)[:x.numel()].reshape(x.shape)


def trapezoid_coefficients(log_a: torch.Tensor, dt: torch.Tensor,
                           logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mamba-3 Eq. 5: beta=alpha*dt*(1-lambda), gamma=dt*lambda.

    Log probabilities avoid both sigmoid saturation in backward and
    prematurely underflowing a probability before it scales dt.
    """
    beta = apply_decay_factors(affine_decay_from_log(-canonical_softplus(logits))[0], dt)
    beta = apply_decay_factors(affine_decay_from_log(log_a)[0], beta)
    gamma = apply_decay_factors(affine_decay_from_log(-canonical_softplus(-logits))[0], dt)
    return beta, gamma


def compose_state_affine(factors: DecayFactors | CompensatedDecayFactors, left_hi: torch.Tensor,
                         left_lo: torch.Tensor, right_hi: torch.Tensor,
                         right_lo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose affine updates with persistent compensated state.

    Retain the primary product's rounding error as well as the two
    update residuals. Remaining factors are exact powers of two.
    """
    first, second, third = factors[:3]
    sh, error = _two_product(left_hi, first)
    sl = error + left_lo * first
    if len(factors) == 4:
        # The fourth lane is the relative residual of the group multiplier.
        # Apply it before the exact power-of-two tail so small multipliers
        # are never materialized as a single underflowed value.
        sl = sl + sh * factors[3]
    sh, sl = _two_sum((sh * second) * third, (sl * second) * third)
    h, e = _two_sum(sh, right_hi)
    return _two_sum(h, (e + sl) + right_lo)
