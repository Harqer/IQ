# Durable IQ runtime

This directory is the source-controlled entry point for the durable Colab workflow; the implementation is in the repository root's `iq_runtime` package. The earlier experiment notebook is historical and is not the durable runtime entry point. No embedded model implementation or live method replacement is needed.

Use a clean checkout of the intended commit. For TPU-only Colab execution, run the repository CLI in a fresh process, without importing Torch or initializing TPU in the notebook kernel:

```sh
python -B -u experiments/mamba3-csa-hca/runtime/launcher.py --prompt "The capital of France is" --max-new-tokens 32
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
run = IQRun(Settings(mode="inference", backend="tpu", allow_cpu_int8=False))
run.initialize()
run.qualify()
run.generate()
```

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
namespace. Schema-10 inference is refused on this branch. After a verified
update, the schema-11 checkpoint can be used for numerical inference testing;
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
against checksummed source-cache rows including a document transition.
A bounded preceding cache chain can be replayed to the checkpoint when future
cache rows are unavailable. A failed proof blocks training and publication.
The verified runtime version is recorded on the new lineage, not retroactively
assigned to the donor.

Run the offline cursor regression tests before physical-device training:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_iq_dataset_cursor.py
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_iq_dataset_cursor_integration.py
```

The integration test uses local synthetic documents through the real
Hugging Face IterableDataset and PyTorch cache/row implementation; no Hub
downloads or accelerator are needed. The real donor replay still runs in
`resume_training` before the optimizer can update.
