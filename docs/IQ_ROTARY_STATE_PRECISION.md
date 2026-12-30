# IQ long-context MIMO rotary and recurrent-state precision

Scope: IQ's schema-11 alternating Mamba-3 MIMO / CSA / HCA runtime. This
change does not alter learned parameters, rank, state width, head count,
attention compression ratios, or the Mamba-3 trapezoidal discretization.
It does not establish the model's effective retrieval context length.

## Phase representation

Mamba-3's data-dependent angle increment is
`pi * tanh(angle_projection) * dt`. Store phase in half-turns instead,
with exact period 2, and carry two FP32 words across every prefill tile,
decode step, and saved session. The operands of the product are the
canonical FP32 tanh and time step. The product residual is preserved
before modular reduction; compensated addition and exact power-of-two
range reduction avoid an ever-growing FP32 radian accumulator. The
quadrant-reduced sin/cos evaluation retains the small phase residual and
the low word of pi. The prefill and recurrent path share these functions.
The phase qualification metrics remain in radians and use circular
distance; the previous radian absolute tolerance is not increased.

The same BF16 input projection also needs the same GEMM geometry in
prefill and decode. Full geometry CPU testing exposed different rounded
value lanes from singleton GEMV and batched GEMM. The recurrence now
uses canonical eight-row projection tiles in both paths, padding the
last physical tile only and slicing the result back to the original
logical token count. This does not advance the recurrence for padding.
It adds physical projection work in single-token decode; measure
performance on the intended deployment backend separately.

This is a finite-precision representation, not exact real arithmetic
for arbitrary inputs or arbitrary context length. FP32 activation
rounding, subnormal underflow, transcendental approximations, backend
lowering, and model training coverage still limit accuracy.

## State storage

Per session at batch 1, each of 18 layers has 64 heads, 64 value
coordinates, 128 recurrent coordinates, and 32 rotary coordinates:
- SSM high word: 36 MiB total.
- SSM low word: 36 MiB total.
- Rotary high and low words: 144 KiB each.
- Prior key and value tensors and six attention caches are additional.

The active SSM precision is not reduced: the adversarial cancellation
test shows that BF16, FP16 and symmetric INT8 storage of the compensation
word can change the next state. Resetting it at a checkpoint boundary
also loses information. Reducing state dimensions or layer count changes
the learned architecture. A full-precision checkpoint followed by
deterministic replay retains the required state, but replay itself does
not reduce the active state's size.

Inactive session snapshots are losslessly ZIP-deflated, retaining the
ordinary Torch archive when smaller. Compression streams through a
bounded buffer and the result is published atomically. Restore bounds
uncompressed archive bytes and uses weights-only loading, with strict
tensor names, shapes, dtypes, and finite checks. Older radian-only
session snapshots are incompatible with the new phase format; training
checkpoint parameter schema is unchanged. Actual snapshot compression
ratios depend on the stored states; a synthetic full-size layer
measured 4,286,949 to 3,897,795 bytes (9.08% smaller), not evidence of
the real checkpoint's compression ratio.

## CPU evidence and remaining limits

`tests/test_iq_rotary_precision.py` checks one million sequential phase
updates against an exact dyadic FP64 oracle, full rotary and SSD
geometry, exact quadrants, wrap gradients, actual full-size MIMO
prefill/decode, lossless snapshot bits, bounded restore, replay, and
negative controls for lossy state quantization. The million-token test
is a phase recurrence test, not a million-token inference claim.

References for the underlying architecture:
- Mamba-3: https://arxiv.org/abs/2603.15569
- Official upstream Mamba source, pinned by IQ:
  https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa

No accelerator execution or long-context language-quality certification
is implied by CPU mathematical tests.
