# Durable IQ runtime

This directory is the source-controlled entry point for the durable Colab workflow; the implementation is in the repository root's `iq_runtime` package. The Colab notebook delegates to this launcher rather than carrying a second model implementation. No embedded model implementation or live method replacement is needed.

Use a clean checkout of the intended commit. For Colab execution with TPU preferred and T4 supported, run the repository CLI in a fresh process, without importing Torch or initializing TPU in the notebook kernel:

```sh
python -B -u experiments/mamba3-csa-hca/runtime/launcher.py --checkpoint-schema 10 --backend auto --prompt "The capital of France is" --max-new-tokens 32
```

The CLI initializes, qualifies, and generates in order and exits on failure. The TPU must be free before launching; the CLI does not release another process's device allocation. The `initialized` status indicates model readiness, not numerical qualification. For interactive programmatic execution in a fresh Python process, from the checkout root:

```python
import sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path.cwd().resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "experiments/mamba3-csa-hca/runtime"))
from iq_runtime.config import Settings
from launcher import IQRun
run = IQRun(Settings(mode="inference", inference_checkpoint_schema=10,
                     backend="auto", allow_cpu_int8=False))
run.initialize()
run.qualify()
run.generate()
```

The inference CLI defaults to schema 11; use `--checkpoint-schema 10` for the
verified fused checkpoint (step 1053 or a later verified descendant). It never
loads a training cursor or optimizer into the inference workflow. Schema 10 is
inference-only; training continues to use the existing explicit migration path.
Attach either a single TPU v5e-1 or a T4 GPU. `--backend auto` probes the available
accelerators; a different Colab runtime must be selected manually if none is usable.

Remote inference writes and optional profiler capture are disabled by default.
Local qualification evidence is still recorded. Opt in to durable writes via
`--persist-inference`, to resume via `--resume-inference` (requires persistence),
and separately to compiler-cache uploads via `--persist-compiler-cache`. Use
`--profile-accelerator` only for performance profiling. Neither removes the
mandatory full-context/logit parity gate. The separate local IQ235 cache now uses
reversible v2 keys in `checkpoints-v2`; old ambiguous cache files remain unchanged
and are not loaded into the new namespace.

### Inference context selection

The completed curriculum length is reported as training metadata rather than a hard inference ceiling. An actual prompt plus generation budget may exceed it, subject to the checkpoint's positional domain, memory admission and numerical validation. To explicitly test a longer window even on a short prompt, set `--context-window 4096` (or another size supported by the loaded checkpoint). This selects an allocation and full-length qualification window, not a declaration of trained context or retrieval quality. Without an explicit window, the runtime chooses the larger of its trained baseline, required attention boundary fixture, and actual request, within the positional domain. Extrapolation requires a successful full-window check. The runtime does not silently shrink a rejected request or change RoPE/Mamba dynamics. The CPU fallback retains its separate resource cap and is not quality-qualified.

The qualification gate is mandatory. A failed check is not a successful inference run. Full-context parity is checked on real checkpoint weights, with identical recurrent states supplied to eager and production block comparisons. Do not change numerical tolerances to pass qualification.

The canonical recurrence retains Mamba-3 rank-4 recurrent decoding, FP32 state updates and rotary semantics. Prefill uses the layer-specific CSA or HCA attention calculation and seeds only its active cache in the same pass. Compiler tracing is opt-in. Optional diagnostic archives are budgeted separately from essential evidence. Profiler captures are separate from generation timing and trace loss is reported rather than suppressed.

Local CPU regression command (from repository root):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:tests python -m unittest discover -s tests -p test_iq_durable_runtime.py
```

## Alternating architecture and recalibration

The one-based mixer schedule is `(MIMO, MIMO, MIMO, CSA, MIMO, MIMO, MIMO, HCA) * 3`.
CSA layers (4, 12, 20) use 4:1 overlapping compression, a learned sparse
indexer and sliding-window attention. HCA layers (8, 16, 24) use disjoint
128:1 compression, all completed summaries and sliding-window attention.
The pretrained Mamba backbone, embedding, MLP, residual norms, vocabulary and
head are preserved. Attention normalization is independent in each layer.

The verified schema-10 checkpoint is a warm-start donor, not a resumable
schema-11 checkpoint. Compatible per-layer projections, sinks, norms and
compressor weights are mapped exactly, and unused compressors/indexer weights
are dropped. The donor remains unchanged. Recalibration begins at a new
512-token curriculum origin with fresh AdamW moments/scaler, the donor's
verified next-data cursor and saved learning rate unless explicitly overridden.
New checkpoints go to `v11-alternating-csa-hca`; inference caches have a new
namespace. Inference explicitly selects the checkpoint architecture: schema 10 executes the
original fused CSA/HCA weights without migration, while schema 11 executes the
alternating schedule. No silent fallback between the lineages is permitted.
After a verified update, the schema-11 checkpoint can be used for numerical inference testing;
that does not establish quality or long-context capability.

Run in a fresh Colab process, after attaching a supported accelerator:

```python
from iq_runtime.config import Settings
from launcher import IQRun  # add runtime directory to sys.path as above
run = IQRun(Settings(mode="train", backend="auto", allow_cpu_int8=False,
                     publish_training=True, single_writer_confirmed=True,
                     train_rows=100))
run.initialize()
```

A subsequent training invocation resumes the new lineage, not the fused donor.
Do not run old and new writers concurrently. The bucket's existing capacity
gate applies; nothing is deleted automatically. Qualify numerical parity on
the physical accelerator and evaluate held-out loss/retrieval before accepting
the new weights. The 4096-token curriculum does not prove million-token quality.

## Acceptance status

The source migration and synthetic CPU regression tests do not establish physical TPU parity. The original full-model cached decode failure and native TPU tracer event overflow remain open pending real-device evidence. This branch must not be deployed as hardware-qualified until those gates pass. The alternating schema-11 architecture intentionally changes the attention mathematics, checkpoint format and retrieval target. Existing numerical tolerances are retained.

### Legacy document-count cursor compatibility

Some schema-10 donors carry `stream: null`, `docs_read` and a buffered token
list rather than a serialized iterable state. The historical continuation
trainer applies the original pinned dataset revision, shuffle seed/buffer,
initial skip and then the consumed-document skip, in that order. The
schema-11 runtime preserves that cursor representation and increments the
document count only when a new source document is consumed. It does not
invent an iterator state or reset the buffered tokens. If the donor did not
record the datasets version, admission requires exact batch and cursor replay
against checksummed source-cache rows including at least three consumed
documents (for count-based cursors).
A bounded preceding cache chain can be replayed to the checkpoint when future
cache rows are unavailable. A failed proof blocks training and publication.
The verified runtime version is recorded on the new lineage, not retroactively
assigned to the donor.

The December 9 producer traceback matches the datasets 5.x parquet loader.
Datasets 5.0 introduced ten-shard shuffle input and 5.1 changed the
interleaving implementation again. The 4.8.5 candidate produced the wrong
document at donor row 1058; 5.2.0 also failed the public-document fingerprint.
The pinned 5.0.1 candidate reproduced the expected 652-token FineWeb-Edu
document and all 20 diagnostic prefix IDs at the exact saved skip position.
The original package version was not recorded, so the full private,
checksummed cache replay remains mandatory before training.

Run the offline cursor regression tests before physical-device training:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_iq_dataset_cursor.py
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_iq_dataset_cursor_integration.py
```

The integration test uses local synthetic documents through the real
Hugging Face IterableDataset and PyTorch cache/row implementation; no Hub
downloads or accelerator are needed. The real donor replay still runs in
`checkpoint_recovery` before the accelerator model is built.
The real-document fingerprint can be checked independently with
`IQ_RUN_LIVE_DATASET_TEST=1 python -m unittest discover -s tests -p test_iq_dataset_cursor_live.py`.


### Paged compressed KV history

The per-layer CSA summary pool, CSA indexer pool, and HCA summary pool are
append-only banks of 256 compressed rows per page (last page may be shorter).
Empty sessions allocate no historical pages. A page is allocated only when its
first complete compressed group arrives; previously allocated pages do not
move. Local attention still uses its existing fixed ring, and Mamba recurrent
state, rotary phase, compressor overlap/tail, and all learned parameters are
unchanged. The page limit is derived from the admitted context and each
compressor's rate, never from the number of currently resident pages.

Prefill and decode read compressed KV and index rows directly from resident
pages. CSA merges page candidates into a global chronological top-k (earlier
rows win ties), retaining at most one page plus top-k vectors. When all HCA
rows fit one 256-row contraction tile, use the trainer's single softmax over
local, selected, live global and sink logits. Only the value contraction
receives zero padding. Separately summing the masses can change the BF16
rounding and flip a close greedy choice. For larger banks HCA merges
FP32 running maxima and exponential masses over local, selected CSA, HCA and
sink logits. A second page traversal recomputes scores, rounds **normalized**
probabilities to the activation dtype, and reduces values with compensated
FP32 accumulation. Unlike a one-pass online numerator with early BF16
rounding, this keeps IQ's training-time probability boundary. No
history-sized scalar logits or KV vector workspace remains. Selection-sensitive
indexer projections use canonical eight-row tiles (zero-padded only at tails)
to avoid partition-dependent FP32 GEMM rounding reversing near-tied top-k
membership. This adds bounded projection work without changing score equations
or introducing an approximate tie threshold.

Dense production prefill advances all 24 causal layers over 128-token prefix
tiles. Mamba uses its existing smaller SSD subtiles and carries the complete
recurrent state; CSA/HCA retain the local ring, completed compressed pages,
and FP32 open-window projections across tile boundaries. Neither mixer is
replaced by the other, and the alternating layer schedule is unchanged.
Only the last token of the last tile is projected to vocabulary logits.
The packed CPU-int8 path retains its established layer-major MLP geometry
because input-dependent quantization scales may otherwise change.

Canonical 256-row attention contractions ensure page-layout-independent
replay. A short final page or alternative storage layout is reblocked one
tile at a time. Compilation still applies to fixed-shape tensor kernels,
not the host page scheduler. Memory admission distinguishes bounded
production workspace from the independent full-prefix reference. The
requested-window test uses a separate replay when the synthetic prefix exceeds
512 tokens. It first requires the same checkpoint to pass a 259-token
dense-versus-streamed logit and top-1 comparison. Then it replays from
position zero for prefill and both decode checks, with fresh state each
time. No live cache is used to construct expected outputs. It retains the
last token at each block for the same-input comparisons.

The reference uses the original 8-token MIMO SSD and normalization math,
not a new recurrence. Aligned 128-token tiles carry the last raw CSA group
for overlap. Stable merges select globally before chronological contraction.
HCA uses the dense reduction up to 256 summaries, then separate passes for
the global maximum, denominator and rounded value contraction, counting the
zero-value sink once. The memory estimate includes independent history and
decode clones. It is not an allocator or accelerator guarantee. Both
actual-prompt oracles remain dense, and full history scans still cost time.
A large synthetic capacity test is not proof of million-token generation.
Full-prefix observations are diagnostic-only and are collected on the host
when multiple tiles are used.

Prompt IDs follow the raw training text convention without automatic special
tokens. Training appends EOS after a completed document; a prompt is open.
The checkpoint tokenizer revision, vocabulary checks and generation stop
IDs still apply. No tokenizer is retrained or substituted.

CPU-only checks from the checkout root (no model download or paid calls):

```sh
OMP_NUM_THREADS=2 python -m pytest -q tests/test_iq_reference_stream.py tests/test_iq_inference_context.py tests/test_iq_readiness.py
```

Research references: [DeepSeek-V4 release inference kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py),
[DeepSeek-V4 production chunked prefill](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.html),
and [Mamba-3 MIMO methodological deep dive](https://goombalab.github.io/blog/2026/mamba3-part2/).

Snapshots copy live summary pages directly into chronological host storage
(without assembling a dense accelerator tensor), with lossless dtype and
the exact compressor tails and recurrent state. Restore validates shape,
position, dtype, and finiteness before filling pages; old dense snapshots
with zero unused slots remain readable when the session identity otherwise
matches. Qualification verifies exact resident page accounting rather than
requiring constant initial allocation. The cache grows with completed
compressed groups; this is not an infinite context guarantee, a context-limit
change, or a claim of accelerator throughput improvement.
