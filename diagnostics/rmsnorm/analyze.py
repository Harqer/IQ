"""No checkpoint or generation: isolate RMSNorm arithmetic from conversion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from exact_oracle import rmsnorm_exact, nearest_word, midpoint
from fp64_rounding import round_fp64, cast_fp64
from iq_model.norm import rms_norm_fp32
from iq_runtime import qualification as qual
from iq_runtime.backend import (
    initialize, eager_scope, precision_scope, compile_inference_graph,
)


def native_fp32(x, w=None, *, eps=1e-5):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.rms_norm(x.float(), (x.shape[-1],),
                          None if w is None else w.float(), eps=eps)


def native_fp64(x, w=None, *, eps=1e-5):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.rms_norm(x.double(), (x.shape[-1],),
                          None if w is None else w.double(), eps=eps)


def fp64_norm(x, w=None, *, eps=1e-5):
    return native_fp64(x, w, eps=eps).to(x.dtype)


def fp64_rne_norm(x, w=None, *, eps=1e-5):
    return cast_fp64(native_fp64(x, w, eps=eps), x.dtype)


def materialized_cast(v, dtype):
    return v.to(dtype)


def count(a, b):
    return int((a.cpu() != b.cpu()).sum().item())


def fixture(dtype):
    data = json.loads((Path(qual.__file__).parent /
                       "fixtures/residual_rms_norm_block5.json").read_text())
    x = torch.tensor(data["row"], dtype=dtype).reshape(1, 1, 2048)
    x = x.expand(1, 6, 2048).contiguous()
    w = torch.zeros(2048, dtype=dtype)
    for lane, scale in data["lanes"].items():
        w[int(lane)] = scale
    return x, w, 1e-5


def cases(dtypes):
    g = torch.Generator().manual_seed(752)
    for dtype in dtypes:
        yield str(dtype) + "/block5", *fixture(dtype)
        x = torch.randn(2, 3, 4, 128, generator=g).to(dtype)
        w = torch.randn(128, generator=g).to(dtype).float()
        yield str(dtype) + "/seed752_weighted", x, w, 1e-5
        yield str(dtype) + "/seed752_unweighted", x, None, 1e-6


def main():
    from fractions import Fraction
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["cpu", "tpu"], required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--precision", choices=["fp32", "fp64", "fp64_rne"], default="fp32")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    # Independent tie cases, both parities and overflow.
    for bits, bias in ((7, 127), (10, 15)):
        last = ((2*bias + 1) << bits) - 1
        for word in ((bias << bits), (bias << bits) + 1, last):
            m = midpoint(word, bits, bias, last)
            assert nearest_word(m, Fraction(1), bits, bias) == word + word % 2
            assert nearest_word(-m, Fraction(1), bits, bias) == (
                (word + word % 2) | 32768
            )

    dtypes: tuple[torch.dtype, ...]
    if args.target == "tpu":
        acc = initialize("tpu")
        device = acc.device
        print("DEVICE", acc.identity(), flush=True)
        paths = [("strict", False, None), ("fused", True, None),
                 ("compiled", True, "tpu")]
        dtypes = (torch.bfloat16,)
    else:
        device = torch.device("cpu")
        paths = [("eager", False, None), ("compiled", False, "aot_eager")]
        dtypes = (torch.bfloat16, torch.float16)
    print("TORCH", torch.__version__, "THREADS", torch.get_num_threads(),
          "PRECISION", args.precision, flush=True)
    if args.precision != "fp32":
        # Metadata alone does not prove the backend retains 53 significant bits.
        v = torch.tensor([1.0 + 2.0**-40], dtype=torch.float64, device="cpu")
        observed = (v.to(device) - 1.0).cpu()
        if not torch.equal(observed, v - 1.0):
            raise RuntimeError("Backend does not preserve the FP64 precision probe")

    failures = 0
    for label, x, w, eps in cases(dtypes):
        expected = rmsnorm_exact(x, w, eps)
        xd = x.double()
        ref64 = xd / (xd.square().mean(-1, keepdim=True) + eps).sqrt()
        if w is not None:
            ref64 = ref64 * w.double()
        # A native FP64-to-low-precision cast may itself double-round.
        # The exact rational oracle remains the authority; report differences.
        print("REFERENCE_CAST", label, count(ref64.to(x.dtype), expected),
              "exact_cast_of_reference", count(round_fp64(ref64, x.dtype), expected),
              flush=True)
        if label.endswith("/block5") and x.dtype == torch.bfloat16:
            assert expected[0, 1, [346, 425, 1515]].tolist() == [
                -0.2001953125, -0.0250244140625, -0.0250244140625
            ]
        # TPU's documented BF16 flush-to-zero is tested separately, not
        # mislabeled as a rounding failure of normal-range activations.
        if args.target == "tpu":
            expected = torch.where(expected.abs() < torch.finfo(x.dtype).tiny,
                                   torch.zeros_like(expected), expected)

        for mode, deferred, backend in paths:
            def route(fn):
                return compile_inference_graph(fn, backend) if backend else fn

            with torch.inference_mode(), eager_scope(device, deferred), precision_scope(device):
                xx = x.to(device)
                ww = None if w is None else w.to(device)
                with torch.autocast(device_type=device.type, dtype=x.dtype,
                                    enabled=device.type == "tpu"):
                    if args.precision != "fp32":
                        fp = route(native_fp64)(xx, ww, eps=eps).cpu()
                        actual = route(fp64_rne_norm if args.precision == 'fp64_rne' else fp64_norm)(xx, ww, eps=eps).cpu()
                    else:
                        fp = route(native_fp32)(xx, ww, eps=eps).cpu()
                        actual = route(rms_norm_fp32)(xx, ww, eps=eps).cpu()
                    host_cast = fp.to(x.dtype)
                    isolated_cast = route(materialized_cast)(fp.to(device), x.dtype).cpu()
            if args.target == "tpu":
                host_cast = torch.where(host_cast.abs() < torch.finfo(x.dtype).tiny,
                                        torch.zeros_like(host_cast), host_cast)
            arithmetic_cast = round_fp64(fp, x.dtype) if fp.dtype == torch.float64 else fp.to(x.dtype)
            if args.target == "tpu":
                arithmetic_cast = torch.where(arithmetic_cast.abs() < torch.finfo(x.dtype).tiny,
                                              torch.zeros_like(arithmetic_cast), arithmetic_cast)
            mismatch = count(actual, expected)
            info: dict[str, object] = {
                "case": label, "mode": mode, "precision": args.precision,
                "normalization_before_output_cast": count(arithmetic_cast, expected),
                "native_host_cast_vs_exact": count(host_cast, expected),
                "isolated_cast_vs_host": count(isolated_cast, host_cast),
                "whole_path_vs_exact": mismatch,
                "fp32_vs_fp64_rounded": count(fp.float(), ref64.float()),
            }
            bad = (actual != expected).nonzero()
            info["examples"] = [
                {
                    "index": i,
                    "native_fp": float(fp[tuple(i)]),
                    "native_fp32_hex": hex(int(fp.float().contiguous().view(torch.int32)[tuple(i)]) & 0xffffffff),
                    "reference_fp64": float(ref64[tuple(i)]),
                    "host_cast": float(host_cast[tuple(i)]),
                    "output": float(actual[tuple(i)]),
                    "expected": float(expected[tuple(i)]),
                }
                for i in bad[:8].tolist()
            ]
            print(json.dumps(info), flush=True)
            failures += mismatch
    print("EXACT MISMATCHES:", failures, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
