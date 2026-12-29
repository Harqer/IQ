# IQ source numerical audit (schema 11 dense runtime)

Scope: the actual Mamba-3 MIMO and alternating CSA/HCA paths used by the
TPU inference launcher, plus their shared CPU/training operators. Baseline:
`911ddb4e87384039f081f4a7128cc6422727d75e`. No checkpoint was retrieved,
no TPU was used, and no architecture, learned weight, state shape, context
limit, compression rate, or qualification tolerance was changed.

## Mathematical findings and corrections

1. **Readout must consume the recurrent state.** The previous SSD dual
   contraction distributed the query across the incoming state and two
   trapezoidal update terms. The distributive law is exact over real numbers,
   but not FP32. Take a state [2^24, 1], a current increment [-2^24, 0],
   and query [1, 1]. The committed state is [0, 1] and the readout must be
   1; the old computation returned 0. Use state-first readout with a
   work-efficient parallel affine prefix. Each token still evaluates
   S = alpha*S_prev + gamma*current + beta*previous, with the original
   MIMO rank contractions and coefficients. Affine composition has
   logarithmic dependency depth. Compensated FP32 addition preserves small
   residuals across cancelling terms. It is not a serial token decode
   fallback. The persisted state still consists of the original FP32 SSM
   and angle plus K/V.
2. **Logical tail, not padding.** The fixed-size SSD wrapper asks the scan
   for the last logical state. Neutral padding must not choose a differently
   associated later prefix. The owning boundary remains differentiable.
3. **Same attention contractions.** The packed single-token GEMM and
   multi-token three-pool graph produced different BF16 outputs even with
   identical operands (2 out of 200 seeded CPU fixtures). Use the trained
   three-pool contraction for both; retain the common sink normalization,
   BF16 probabilities, and masks. All 200 fixtures then matched.
4. **Canonical candidate ordering.** The local ring can iterate physical
   slots instead of absolute positions after wraparound. CSA can also
   sort by indexer score in one route and time in another. Keep identical
   stable top-k membership, ties, and causal validity but enumerate
   candidates chronologically, including the no-sparse-selection case.
   This changes enumeration, not retrieval or model mathematics. The
   independently implemented original attention reference remains intact.

The preceding rotary phase fix is retained. RMSNorm compensation,
trapezoidal coefficient generation, learned rotary factors, Q/K normalization,
CSA overlap groups, HCA full groups, attention sinks, residual and MLP
projections, and both context/generation parity gates remain in place.

## Reproduce without a TPU

Use CPU PyTorch 2.13.0 (the version pinned by the TPU runtime), with the
repository's Python requirements installed. From the repo root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python -m unittest tests.test_iq_source_numerics tests.test_iq_durable_decay \
    tests.test_iq_durable_memory_reuse tests.test_iq_durable_reductions
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python diagnostics/numerical_parity/synthetic_24.py
```

The synthetic composition fixture uses the actual committed Block and Model
forward methods and the actual IQSession, with four reduced-width randomly
initialized 24-layer models. It exercises a 510-token prefill followed by
the two decode steps crossing token 512. It is not a real IQ checkpoint or
proof of checkpoint quality.

| CPU synthetic 24-layer case | Old maximum logit deviation | Corrected |
| --- | ---: | ---: |
| seed 1, token 511 | 0 | 0 |
| seed 1, token 512 | 0.031982421875 | 0 |
| seed 2, token 511 | 0 | 0 |
| seed 2, token 512 | 0.037109375 | 0 |
| seed 3, token 511 | 0 | 0 |
| seed 3, token 512 | 0 | 0 |
| seed 4, token 511 | 0.01953125 | 0 |
| seed 4, token 512 | 0.015625 | 0 |

Separate ablations on the same eight comparisons yielded maximum deviations
of 0.03125 for attention-only and 0 for Mamba-only. Attention-only left four
nonzero comparisons (including one previously exact case). This identifies
the state-first Mamba correction as the decisive change **for this fixture**,
not necessarily the sole cause on the real checkpoint. Both independent
attention-order defects still warrant correction.

The corrected CPU path matched all eight logits, with identical top-1
tokens. The previous values also passed the existing tolerance in this
particular synthetic fixture. The numerical tests include independently
evaluated FP64 recurrence, cancellation, padding, attention membership and
ring order, and training gradients. The final bulk CPU suite passed all
91 tests (53 durable-runtime and 38 model/context/regression tests). Ruff,
Pyflakes, Mypy, and bytecode compilation also passed.

## Performance and acceptance limitations

The source correction changes the computational schedule of the SSD chunk,
not the Mamba-3 recurrence or the surrounding architecture. A state-first
scan uses transient time-by-state banks, bounded here to sixteen heads;
it costs more compute/workspace than the prior dual readout. On one
full-geometry CPU tile (batch 1, T=8, rank 4, heads 64, state 128,
value 64), warm CPU Inductor medians were 7.165 ms for the old dual
kernel and 68.756 ms for the corrected scan. These are CPU measurements,
not estimates of TPU throughput. No production performance certification
is implied. Do not merge as an optimized production kernel until the
performance tradeoff is assessed.

The original actual-checkpoint TPU failure (decode deviation 0.09375) is
not reproduced by the reduced-width synthetic fixture. Its complete
resolution cannot be established by source analysis or CPU arithmetic
alone; TorchTPU/XLA may implement shape-dependent precision and fusion
differently. No numerical threshold was changed and generation remains
blocked on failed qualification.

## Follow-up: avoid premature underflow in affine decay composition

The first corrected scan still multiplied two decay factors before applying
them to the incoming state. This is another finite-precision defect, not a
change to the Mamba-3 recurrence. For example, take a four-token tile with
initial state (2^{100}), no updates, and log-decays [0, 0, -60, -60].
The individual FP32 decay factors are nonzero, but their final pair product
underflows to zero. The old scan returns zero; the independent FP64
recurrence expects approximately 9.7198985e-23, a *normal* binary32 number.
The corrected scan returns approximately 9.7198992e-23.

For the established contract of FP32 per-token coefficients (0 <= alpha <= 1),
represent a composite decay by (m, s), where alpha_product = m * 2^(-48*s),
and either m = 0 or 2^(-48) <= m <= 1. Pair multiplication has a lower
nonzero bound of 2^(-96), so it cannot prematurely underflow in binary32.
Renormalization by a power of two is exact. Apply the mantissa and
normal power-of-two factors to the state in stages instead of first
materializing their potentially unrepresentable product. Six shifts
necessarily round to zero for any finite FP32 state: 2^128 * 2^(-288)
is below half of the smallest binary32 subnormal. This leaves the
per-token coefficients, current/previous rank contractions, state shape,
trapezoid rule, rotary process, and state-first readout untouched.

The tree is vectorized, retains linear work and logarithmic dependency
depth, and uses the original head tile limit. A static-lane alternative
was examined but rejected because of its increased compilation graph size.
In CPU Dynamo capture of the affine scan alone, the vectorized schedule
had 323 vs 480 operations for T=8 and 623 vs 2500 for T=32; both produced
one graph without graph breaks. All 72 tested normal/extreme random
scan fixtures matched the two schedules bit for bit. These are graph
operation counts, not TPU timings.

A single packed eager/compiled operator gate in `03_source.py` checks the
state cancellation and the decay-underflow example before recovering
model weights. The packed inputs are representable in both BF16 and FP16.
The independent exact-cancellation and FP64 decay expectations are not
derived from the implementation being tested. This new gate does not
replace or weaken any of the existing checkpoint, context, or generation
qualification gates. The durable CPU CI workflow also explicitly runs
the source-numerics regression and the static checks.

The correction is scoped to forward recurrence with the existing FP32
per-token coefficient contract. It cannot guarantee real-arithmetic
exactness for arbitrary extreme inputs: alpha itself may underflow on
conversion, sums may overflow, and extreme backward adjoints may underflow
even when a later gradient product would be representable. Ordinary
gradient fixtures are checked against the independent FP64 recurrence;
the extreme exponent fixture is a forward-inference regression, not
certification of arbitrary ill-conditioned training gradients.

Production deployment and accelerator throughput are still unqualified.
The actual schema-11 checkpoint has not been run here, and no TPU was
used. The full state-first prefill kernel still has more transient state
work than the original dual contraction; no throughput recovery is
claimed. The optional `benchmark_ssd.py` measures a full-geometry
CPU operator, either eager or with full-graph CPU Inductor; it is not
a prediction of TPU speed.

### Final CPU evidence

- 53 durable-runtime regressions and 42 model/context/numerical regressions
  (including the full-geometry SSD test): 95 distinct tests passed.
- Four reduced-width 24-layer models, 510-token prefill, two cached decode
  steps: all eight logit comparisons had exactly zero maximum deviation.
- Actual SSD geometry (B=1, T=8, rank=4, N=64, P=64, S=128), synthetic
  BF16 operands and independent FP64 reference: output max absolute
  error 2.3841858e-7, state max absolute error 1.4901161e-8.
- Independent production RMSNorm audit: zero exact rounding mismatches.
- Ruff, Pyflakes and Mypy passed for the modified implementation and
  diagnostics; all 281 Python sources compiled.
- The final full-geometry CPU Inductor graph compiled and passed its
  eager numerical comparison. One run measured 95.298 ms warm median while
  other CPU validation jobs were running; not a controlled comparison
  to earlier timings, and not evidence of recovered production speed.

The correction remains on the audit branch, not main. No actual checkpoint,
optimizer update, TPU run or generation qualification is represented by
these CPU results.

## Full-geometry follow-up: remove state-bank overhead and leaf underflow

Baseline: audited revision `a59b89b8431351a3c33c927dcd5ecf2c4bb2b36b`.
The earlier rejection of an entirely lane-unrolled T=32 graph is superseded
by a bounded hybrid schedule: static lane microtrees only at T<=8, and
vectorized outer tree levels for larger tiles. The original recurrence,
rank-4 MIMO contractions, 16-head tile, compensated high/low state, and
logical final state are unchanged.

The CPU eager profile identified state concatenations and compensated
add/subtract operations as the dominant work (about 86.8% of profiled CPU
time). The rank GEMMs accounted for about 4%. The new schedule precomputes
decay factors on small head/time tensors, composes the same independent
pairs and fills the same intervening prefixes, and stacks the rounded
states once on the production eight-token tile. Thus it retains linear
work and logarithmic dependency depth without concatenating/interleaving
full-size compensated banks at each microtree level. For T>8, the outer
vectorized levels bound the size of the captured lane graph. The existing
conservative memory admission estimate is deliberately retained, since
CPU timings are not measurements of accelerator peak memory.

A second distinct underflow defect was found in the leaf decay:
exp(-110) rounds to zero in binary32, yet 2^100 * exp(-110) is a
nonzero normal binary32 value. Shared decay arithmetic now range-reduces
nonpositive log-decays before materializing a subnormal exponential,
representing the value as m * 2^(-48*s), with normalized m. For example,
48*ln(2) = 33.25 + 0.02106466687737; the first part and its product with
the small integer shift are exact, so the remainder can be evaluated
without a large rounded-log subtraction. Normal FP32 alpha uses the
original native exponential and multiplication order. Scaling is shared
by the recurrent step, SSD prefill and previous-token trapezoidal
coefficient beta. No FP64 arithmetic is introduced into production.
At log_a <= -200, even the largest finite FP32 state multiplied by the
exact exponential is below half the least FP32 subnormal; zero is then
the correct rounded finite-state result. The packed operator gate now
includes the independent leaf-underflow case as well as the previous
composed-decay and state-cancellation cases.

CPU-only evidence (PyTorch 2.13.0+cpu, one intra-op thread):

- Full rank/head/state/value geometry: R=4, N=64, S=128, P=64.
  Independent FP64 oracle passed B/T = 1/8, 1/16, 1/32 and 4/8; full
  B=1,T=8 FP32 gradients also passed an independent recurrent oracle.
- 215,047 log-decay/state-magnitude combinations: no premature zero
  observed, maximum relative error for normal outputs 5.15e-7.
- Controlled same-process comparison of the exact preceding source and
  corrected kernel, same seeded full-geometry operands and full-graph
  CPU Inductor, alternating measurement order over nine warm repetitions:
  54.805 ms vs 18.871 ms median, a 2.90x speedup. Eager output and final
  state were bitwise identical on the ordinary fixture. Both compiled
  versions had identical maximum deviations from the common eager
  reference. For the corrected compiled operator on the independent
  typical-magnitude FP64 fixture, maximum absolute output and state
  errors were 2.3841858e-7 and 1.4901161e-8 respectively.
- 99 distinct CPU regression tests passed, and all eight reduced-width
  24-layer synthetic cached/reference logit comparisons were exact.
- Ruff, Pyflakes, Mypy and syntax/bytecode compilation passed on the
  changed source; all 282 Python sources compiled.

These findings establish the tested source arithmetic and the CPU
schedule improvement, not the theoretical exactness of arbitrary
floating-point sums or arbitrary extreme training gradients. The FP32
coefficient contract still rounds beta and gamma before their rank
contractions; unrepresentable coefficients/updates, overflow, arbitrary
ill-conditioned dot products, and extreme adjoints are not certified.
The independent gradient check covers ordinary inputs. Different
floating-point association across chunk partitions can still round
differently; no tolerance is relaxed. The actual trained checkpoint and
accelerator-specific compiler and performance behavior remain unqualified.
No TPU/GPU was used, and no accelerator-run recommendation is made.
