"""T4-specific fused greedy token reduction; native TPU/CPU path stays portable."""
from functools import lru_cache
from pathlib import Path
import hashlib
import math


@lru_cache(maxsize=1)
def load_token_reduction():
    import torch
    from torch.utils.cpp_extension import load, CUDA_HOME, is_ninja_available
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("IQ CUDA token reduction targets the T4 (SM75)")
    if CUDA_HOME is None or not (Path(CUDA_HOME) / 'bin' / 'nvcc').is_file():
        raise RuntimeError("IQ T4 token reduction requires the Colab CUDA toolkit (nvcc)")
    if not is_ninja_available():
        raise RuntimeError("IQ T4 token reduction requires Ninja")
    root = Path(__file__).resolve().parent / 'cuda'
    src = root / 'token_reduce.cu'
    digest = hashlib.sha256(src.read_bytes() + (root / 'token_reduce.h').read_bytes()).hexdigest()[:16]
    load(name='iq_token_reduce_' + digest, sources=[str(src)],
         extra_cuda_cflags=['-O3', '-gencode=arch=compute_75,code=sm_75'],
         is_python_module=False, with_cuda=True)
    return torch.ops.iq_cuda.token_reduce.default


def reduce_token(logits):
    return load_token_reduction()(logits.contiguous())


def verify_token_reduction(device):
    """Fail before downloading model weights if actual compiled CUDA is incorrect."""
    import torch
    from .cache import native_token_statistics
    from contextlib import nullcontext
    # A non-default stream exercises the ordering boundary and guards against
    # accidentally launching either pass on CUDA's default stream.
    scope=torch.cuda.stream(torch.cuda.Stream(device=device)) if device.type=='cuda' else nullcontext()
    with scope:
        def check(logits):
            expected=native_token_statistics(logits)
            actual=reduce_token(logits)
            torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
            torch.testing.assert_close(actual[2], expected[2], rtol=2e-6, atol=2e-6)
        for count in (1, 31, 32, 33, 255, 256, 257, 40961, 128256):
            logits = (torch.arange(count, device=device, dtype=torch.float32) % 29) - 14
            logits[0] = 19
            logits[-1] = 19
            check(logits)
            # Unique tail maximum also falsifies an always-zero argmax.
            logits[-1] = 20
            check(logits)
        check(torch.full((257,),-torch.finfo(torch.float32).max,device=device))
        for invalid in (math.nan, math.inf, -math.inf):
            logits = torch.tensor([1., invalid, 2.], device=device)
            if reduce_token(logits)[1].item() != 0:
                raise RuntimeError("CUDA token reduction accepted nonfinite logits")
