import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile

repo = Path("/content/IQ-inference-b64326a")
revision = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
).strip()
print("IQ revision:", revision, flush=True)
assert revision in {
    "b64326a95141e884e00505dedaab7ef6617ddafa",
    "ccfb0944dd1d5feaffa33ffab9783d26dea7e1f0",
}, "Unexpected IQ revision; report it before continuing."
assert not subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain"], text=True
).strip(), "IQ checkout is not clean."

root = Path(tempfile.mkdtemp(prefix="iq-rmsnorm-rne-"))
worker = root / "probe.py"
source = r'''
import json
from pathlib import Path
import traceback

import torch
from torch.nn import functional as F
from iq_model import norm
from iq_model.state import mamba3_cpu
from iq_runtime import qualification as qual
from iq_runtime.backend import (
    initialize, eager_scope, precision_scope, compile_inference_graph
)

acc = initialize("tpu")
device, dtype = acc.device, acc.dtype
assert dtype == torch.bfloat16
print("HARDWARE:", acc.identity(), flush=True)

fixture = json.loads(
    (Path(qual.__file__).parent / "fixtures/residual_rms_norm_block5.json")
    .read_text()
)
row = torch.tensor(fixture["row"], dtype=dtype, device="cpu")
x = row.reshape(1, 1, 2048).expand(1, 6, 2048).contiguous()
w = torch.zeros(2048, dtype=dtype, device="cpu")
lanes = [346, 425, 1515]
for lane, scale in fixture["lanes"].items():
    w[int(lane)] = scale
xd = x.double()
ref64 = xd * w.double() / (xd.square().mean(-1, keepdim=True) + 1e-5).sqrt()
ref = ref64.to(dtype)
assert ref[0, 1, lanes].tolist() == [
    -0.2001953125, -0.0250244140625, -0.0250244140625
]

def fp32_norm(x, weight=None, *, eps=1e-5):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.rms_norm(
            x.float(), (x.shape[-1],),
            None if weight is None else weight.float(), eps=eps
        )

def cast_native(x):
    return x.to(torch.bfloat16)

def round_bits(x):
    assert x.dtype == torch.float32
    bits = x.contiguous().view(torch.int32)
    upper = (bits >> 16) & 65535
    lower = bits & 65535
    increment = ((lower > 32768) |
                 ((lower == 32768) & ((upper & 1) != 0))).to(torch.int32)
    rounded = (upper + increment) << 16
    nonfinite = (bits & 0x7f800000) == 0x7f800000
    nan = nonfinite & ((bits & 0x007fffff) != 0)
    special = (upper << 16) | (nan.to(torch.int32) << 22)
    rounded = torch.where(nonfinite, special, rounded)
    return rounded.view(torch.float32).to(torch.bfloat16)

class ExplicitBF16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return round_bits(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.float()

def cast_explicit(x):
    return ExplicitBF16.apply(x)

def candidate(x, weight=None, *, eps=1e-5):
    y = fp32_norm(x, weight, eps=eps)
    if x.dtype == torch.bfloat16:
        return cast_explicit(y)
    return y.to(x.dtype)

def bits_equal(a, b):
    a, b = a.cpu(), b.cpu()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.bfloat16:
        return torch.equal(a.contiguous().view(torch.int16),
                           b.contiguous().view(torch.int16))
    return torch.equal(a, b)

def report(label, actual, expected):
    actual, expected = actual.cpu(), expected.cpu()
    n = int((actual != expected).sum().item())
    print(label, "mismatches:", n, flush=True)
    return n == 0 and actual.shape == expected.shape and actual.dtype == expected.dtype

def residual_report(label, actual, expected):
    actual = actual.cpu()
    print(label, "lanes:", actual[0, 1, lanes].float().tolist(), flush=True)
    return report(label, actual, expected)

# Neighboring FP32 values around both even and odd BF16 midpoints,
# both signs, zero, subnormal, largest finite, and infinities.
words = [
    0x3f807fff, 0x3f808000, 0x3f808001,
    0x3f817fff, 0x3f818000, 0x3f818001,
    0xbe4c7fff, 0xbe4c8000, 0xbe4c8001,
    0xbccc7fff, 0xbccc8000, 0xbccc8001,
    0x00000000, 0x80000000, 0x00008000, 0x00008001,
    0x80008000, 0x80008001, 0x7f7fffff, 0xff7fffff,
    0x7f800000, 0xff800000,
]
probe = torch.tensor(
    [v if v < 2**31 else v - 2**32 for v in words],
    dtype=torch.int32, device="cpu"
).view(torch.float32)
probe_ref = probe.to(dtype)
assert bits_equal(round_bits(probe), probe_ref), "CPU rounding probe failed"
print("CPU ROUNDING PROBE PASS", flush=True)

# Cloud TPU BF16 flushes subnormals to zero. Keep the normal-range
# RNE midpoint gate bit-exact, and require zero for underflow separately.
underflow = (probe != 0) & (probe_ref.abs() < torch.finfo(dtype).tiny)
def device_probe_ok(actual):
    actual = actual.cpu()
    normal_ok = bits_equal(actual[~underflow], probe_ref[~underflow])
    underflow_ok = bool((actual[underflow] == 0).all())
    print("Normal-range RNE:", normal_ok,
          "documented underflow-to-zero:", underflow_ok, flush=True)
    return normal_ok and underflow_ok

original = norm.rms_norm_fp32
checks = {}
for mode, deferred, backend in [
    ("strict_eager", False, None),
    ("deferred_eager", True, None),
    ("compiled", True, "tpu"),
]:
    print("\nMODE:", mode, flush=True)
    def path(fn):
        return compile_inference_graph(fn, backend) if backend else fn
    try:
        with eager_scope(device, deferred), precision_scope(device):
            with torch.autocast(device_type=device.type, dtype=dtype):
                xx, ww = x.to(device), w.to(device)
                fp = path(fp32_norm)(xx, ww).cpu()
                residual_report("FP32 vs correctly rounded FP64", fp, ref64.float())
                residual_report("CPU cast of TPU FP32", fp.to(dtype), ref)
                # Independent, materialized FP32 input avoids fusing the norm.
                residual_report("TPU cast of TPU FP32",
                                path(cast_native)(fp.to(device)), ref)
                residual_report("Production RMSNorm",
                                path(original)(xx, ww), ref)
                native = path(cast_native)(probe.to(device)).cpu()
                explicit = path(cast_explicit)(probe.to(device)).cpu()
                print("Native conversion bit parity:",
                      device_probe_ok(native), flush=True)
                checks[mode + ".conversion"] = device_probe_ok(explicit)
                print("Explicit conversion bit parity:",
                      checks[mode + ".conversion"], flush=True)
                checks[mode + ".residual"] = residual_report(
                    "Candidate RMSNorm", path(candidate)(xx, ww), ref
                )
            with torch.autocast(device_type=device.type, enabled=False):
                grad_input = probe[:12].to(device).requires_grad_(True)
                upstream = torch.arange(1, 13, dtype=dtype, device="cpu")
                out = path(cast_explicit)(grad_input)
                grad, = torch.autograd.grad(out, grad_input, upstream.to(device))
                checks[mode + ".gradient"] = bits_equal(grad, upstream.float())
                print("Conversion gradient parity:",
                      checks[mode + ".gradient"], flush=True)
    except Exception:
        traceback.print_exc()
        checks[mode + ".exception"] = False

if all(checks.get(mode + "." + test, False)
       for mode in ("strict_eager", "deferred_eager", "compiled")
       for test in ("conversion", "residual", "gradient")) and all(checks.values()):
    # Run the original, unchanged qualification functions using the candidate
    # shared normalization implementation in this process only.
    old_bc = mamba3_cpu.rms_norm_fp32
    old_qual = qual.rms_norm_fp32
    norm.rms_norm_fp32 = candidate
    mamba3_cpu.rms_norm_fp32 = candidate
    qual.rms_norm_fp32 = candidate
    try:
        for deferred in (False, True):
            print("ORIGINAL B/C GATE:", qual.verify_mamba_bc_norm(
                device, dtype, "tpu", deferred
            ), flush=True)
            print("ORIGINAL RESIDUAL GATE:", qual.verify_residual_rms_norm(
                device, dtype, "tpu", deferred
            ), flush=True)
    finally:
        norm.rms_norm_fp32 = original
        mamba3_cpu.rms_norm_fp32 = old_bc
        qual.rms_norm_fp32 = old_qual
    print("CANDIDATE PASS: both original gates and conversion gradients", flush=True)
else:
    print("CANDIDATE NOT QUALIFIED:", json.dumps(checks), flush=True)
    raise SystemExit(1)
'''
ast.parse(source, filename=str(worker))
compile(source, str(worker), "exec")
worker.write_text(source)
env = os.environ.copy()
env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = str(root / "tier3")
env["PYTHONDONTWRITEBYTECODE"] = "1"

log = root / "worker.log"
with log.open("w") as f:
    p = subprocess.Popen(
        [sys.executable, "-B", "-u", str(worker)],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1
    )
    if p.stdout is None:
        raise RuntimeError("Diagnostic subprocess stdout unavailable")
    for line in p.stdout:
        f.write(line)
        f.flush()
        if not line.startswith(("I0000", "W0000")):
            print(line, end="", flush=True)
    code = p.wait()
print("EXIT:", code, "\nCOMPLETE LOG:", log)
if code:
    print("Do not apply the candidate or restart training.")
