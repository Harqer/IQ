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

## Partition-persistent SSD and compressor fidelity audit (2026-12-29)

Scope: schema-11 dense IQ experiment at baseline
`f0b5dfbb0c7539ce73830f0d0f03d14aad19026b`, not unrelated historical
experiments or the separate 4096-wide IQ v2 implementation.
The design remains 24 layers: 18 rank-4 Mamba-3 MIMO mixers and three
CSA (layers 4,12,20) plus three HCA (8,16,24), with 4/128 compression,
local attention, shared compressed KV, index selection and attention sink.
No learned parameter shape, checkpoint schema, layer assignment, or
context policy is changed.

### Independent mathematical specification

Primary sources: [Mamba-3, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html),
the [pinned upstream Mamba module](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba3.py),
its [rank-MIMO recurrence](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py),
[pinned rotary step](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py),
[DeepSeek-V4 technical report](https://arxiv.org/abs/2606.19348) and
[official compressor implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py).

For each head, the exponential-trapezoidal coefficients are
`alpha=exp(A*dt)`, `lambda=sigmoid(trap)`,
`beta=alpha*dt*(1-lambda)`, `gamma=dt*lambda`.
With rank-specific projected values X and rotated keys K, the MIMO state
update is
`S_t = alpha_t*S_(t-1) + gamma_t*sum_r(X_t[r] outer K_t[r]) +
beta_t*sum_r(X_(t-1)[r] outer K_(t-1)[r])`.
The state-first readout contracts each rank query against the rounded SSM
before the existing skip, SiLU gate and output-rank contraction.
Affine maps compose as `(a2,u2) o (a1,u1) = (a2*a1,a2*u1+u2)`.
This justifies the parallel prefix tree, including a logical tail.
Neither the trapezoidal discretization nor rank geometry is replaced.

### Corrections

1. **Persistent compensation**: before, the scan retained a low word only
   inside a tile. For half-decay, updates 65536, 2^-9, -16384 produce a
   last state 2^-10 per coordinate when the rounded leaf alpha is 1/2.
   A split after the second token erased it; the 128-coordinate readout
   was 0 instead of 0.125. Store the low word as FP32 alongside the
   rounded SSM, carry through eager, fixed compiled tiles, recurrent
   decode, ownership transfer, clone, reset, and serialization. Compensate
   ordinary state multiplication and grouped decay factors as well.
   Both state words must cross every continuation boundary; one-shot
   rounded snapshots are explicitly not sufficient for recurrence.
2. **Stable trapezoid coefficients**: compute both log-probabilities via
   softplus of the opposite sign, scale by dt before a probability can
   prematurely underflow, and retain the small derivative of the large
   probability at +/-20. At logit -90 and dt 100, the current coefficient
   is normal FP32 rather than zero. The real formula is unchanged.
3. **Heavy-tail derivative**: the pinned implementation's two clamps
   have derivative 2 at their shared zero, despite the specified C1 map
   having derivative 1. Use explicit branches with the correct derivative.
4. **Mixed storage**: previous K and V use their actual cache storage
   dtype for every token, including when the current projection is wider.
   The previous-V path previously used an unrounded value inside a tile.
5. **Compressor precision**: the official V4 compressor projects keys and
   channel gates in FP32, adds channel position bias, pools in FP32,
   then converts to the activation dtype before RMSNorm and rotary.
   Use this same path in training, full-prefix reference, eager and
   compiled cache updates; keep bounded pending/overlap projections
   FP32. Keep the existing attention probability/FP32-accumulator
   contract and shared KV/causal selection. Rotate the trailing
   interleaved attention pairs in FP32 before one output conversion;
   retain Mamba's distinct half-split data-dependent rotary recurrence.
6. **Rotary partition**: independently reproduced the preceding revision's
   510-token exact-Q failure. BF16 projections and tanh were bitwise
   identical; four dt softplus lanes differed by up to 1.49e-8 solely
   because of the CPU SIMD tail. Canonical full 64-lane elementwise
   activation geometry removes that artifact, including in decode.
   The real softplus equation and independent sequential angle oracle
   are also checked. Existing exact Q/K gates were not weakened.

### Numerical contract and limits

The additional persistent SSM roundoff buffer costs
64*64*128*4 = 2 MiB per Mamba layer per sequence, or 36 MiB for all
18 Mamba layers at batch 1. The cache budget, including FP32 compressor
tails, is updated; the workspace estimate is deliberately conservative.
The checkpoint weights/schema remain unchanged. Older inference
snapshots lacking the extra state tensor cannot be restored (strict slot
identity and source-bound session keys). No continuation silently
initializes the missing residual.

FP32 normal leaf exponential rounding is intentionally retained; the
compensated state is not arbitrary-precision arithmetic. Rank GEMM
rounding, underflow/overflow outside the representable intermediate
range, and native transcendental approximations still impose bounds.
The pinned MIMO rotary kernel accumulates unwrapped FP32 phase; this
audit preserves that contract, not an untrained YaRN/phase redesign.
Long-context phase error, model retrieval quality beyond training,
backend-specific lowering and real-checkpoint logits are not established
by CPU synthetic oracles. No TPU or GPU execution or certification
was performed. In particular, these results do not prove the original
512-token checkpoint decode failure is eliminated on its real backend.

Regression coverage includes independent binary64 recurrence and
gradients over the real SSD geometry (R=4, N=64, P=64, S=128; B/T =
1/8, 1/16, 1/32, 4/8), exact full-geometry split and padded CPU
AOT-eager cancellation, mixed cache precision, non-dyadic composite
decay, saturated-logit coefficients and derivatives, persisted low-word
recovery and rejection of incomplete old state, FP32 compressor oracle
under BF16 autocast, multiwrap causal attention, and the 510-token
rotary boundary. The mandatory source arithmetic probe also now
requires the compensated boundary to survive a split.

Local CPU validation: 53 durable-runtime tests, 46 source/checkpoint/
context/readiness tests, 10 compressed-attention tests, 4 rotary/decode
partition tests, 9 new mathematical-contract tests, and 10 standalone
CPU Mamba tests passed (132 distinct tests; the overlapping two
trapezoid tests are counted once). The extended startup arithmetic
probe was rerun independently. The new full-geometry split gradient
test passes the existing forward and gradient tolerances. Ruff undefined
names and F/E9 checks, Pyflakes, Mypy of standalone touched files and
numerical diagnostic modules, and compilation of all 283 tracked/new
Python sources passed. Stage files use an injected shared namespace
and are syntax-compiled rather than incorrectly type-checked as
standalone modules. No paid hardware, checkpoint update, or inference
was used.
