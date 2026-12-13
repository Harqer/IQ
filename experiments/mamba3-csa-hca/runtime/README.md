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

The canonical recurrence retains Mamba-3 rank-4 recurrent decoding, FP32 state updates and rotary semantics. Prefill uses the shared CSA/HCA calculation and seeds its cache in the same pass. Compiler tracing is opt-in. Optional diagnostic archives are budgeted separately from essential evidence. Profiler captures are separate from generation timing and trace loss is reported rather than suppressed.

Local CPU regression command (from repository root):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:tests python -m unittest discover -s tests -p test_iq_durable_runtime.py
```

## Acceptance status

The source migration and synthetic CPU regression tests do not establish physical TPU parity. The original full-model cached decode failure and native TPU tracer event overflow remain open pending real-device evidence. This branch must not be deployed as hardware-qualified until those gates pass. No checkpoint format, training objective, numerical threshold, or model architecture change is intended.
