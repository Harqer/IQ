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
