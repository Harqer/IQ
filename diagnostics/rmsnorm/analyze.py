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
    initialize, eager_scope, precision_scope, compile_inference_graph, precision_probe,
)


def native_fp32(x, w=None, *, eps=1e-5):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.rms_norm(x.float(), (x.shape[-1],),
                          None if w is None else w.float(), eps=eps)


def fp32_norm(x, w=None, *, eps=1e-5):
    return native_fp32(x, w, eps=eps).to(x.dtype)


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
        yield str(dtype) + "/block13_bc", *qual.mamba_bc_norm_fixture(dtype), 1e-5
        x = torch.randn(2, 3, 4, 128, generator=g).to(dtype)
        w = torch.randn(128, generator=g).to(dtype).float()
        yield str(dtype) + "/seed752_weighted", x, w, 1e-5
        yield str(dtype) + "/seed752_unweighted", x, None, 1e-6


def attention_boundary(device, dtype, backend, deferred, mode):
    """Synthetic real CSA/HCA cache operators; cross both actual group rates."""
    from iq_runtime.model import AttentionMixer, original_attention_forward
    from iq_runtime.cache import AttentionCache
    from iq_model.attention.compressed import CompressedContextConfig

    torch.manual_seed(12)
    cfg = CompressedContextConfig(
        hidden_size=8, num_attention_heads=2, head_dim=4, q_lora_rank=8,
        partial_rotary_dim=4, max_position_embeddings=512, sliding_window=7,
        csa_compress_rate=4, hca_compress_rate=128, o_groups=1, o_lora_rank=4,
        index_n_heads=2, index_head_dim=4, index_topk=2,
    )
    m = AttentionMixer(cfg, mode).eval().to(device, dtype=torch.float32)
    x = (torch.randn(1, 130, 8) * .1).to(device, dtype=dtype)
    # Same numerical thresholds as the production runtime.
    def check(a, b):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=.05, rtol=.01)

    with torch.inference_mode(), eager_scope(device, deferred), precision_scope(device), torch.autocast(device_type=device.type, dtype=dtype):
        q = torch.tensor([129], device=device)
        target = torch.zeros(1, dtype=torch.long, device=device)
        retrieval = torch.zeros(1, device=device)
        expected, _ = m(x, q, target, retrieval)
        original, _ = original_attention_forward(m, x, q, target, retrieval)
        check(expected, original)
        full = AttentionCache(m, 130, device, dtype)
        full.prefill(m, x)
        for compiled in (False, True):
            cache = AttentionCache(m, 130, device, dtype)
            before = cache.bytes()
            fn = compile_inference_graph(cache.static_decode, backend) if compiled else None
            out = [cache.prefill(m, x[:, :126])]
            for piece in x[:, 126:].split(1, dim=1):
                out.append(cache.decode(m, piece, compiled=fn))
            check(torch.cat(out, 1), expected)
            assert cache.bytes() == before and cache.pos == 130
            for (name, comp), (ref_name, ref) in zip(cache.compressors(), full.compressors(), strict=True):
                assert name == ref_name and (comp.count, comp.tail) == divmod(130, comp.rate) == (ref.count, ref.tail)
                check(comp.pool[:, :comp.count], ref.pool[:, :ref.count])
                check(comp.pending_k[:, :comp.tail], ref.pending_k[:, :ref.tail])
                check(comp.pending_g[:, :comp.tail], ref.pending_g[:, :ref.tail])
                if comp.overlap:
                    check(comp.prev_k, ref.prev_k)
                    check(comp.prev_g, ref.prev_g)
            print(mode, "compiled" if compiled else "eager", "PASS", flush=True)


def run_gate(gate, device, target):
    from iq_runtime.config import Settings
    backend = "tpu" if target == "tpu" else "aot_eager"
    deferred = target == "tpu"
    dtype = torch.bfloat16
    policy = Settings().inference_policy("tpu")
    policy.update(mamba_prefill_compile_backend=backend, mamba_compile_backend=backend,
                  deferred_fusion=deferred)
    if gate == "precision":
        a = torch.full((2, 2), 300., device=device)
        with precision_scope(device), torch.autocast(device_type=device.type, dtype=dtype):
            assert (a @ a).dtype == dtype
            with torch.autocast(device_type=device.type, enabled=False):
                torch.testing.assert_close((a.float() @ a.float()).cpu(),
                                           torch.full((2, 2), 180000.), rtol=1e-5, atol=1.)
        result = precision_probe(device, backend=backend, compute_dtype=dtype)
    elif gate == "bc":
        result = qual.verify_mamba_bc_norm(device, dtype, backend, deferred)
    elif gate == "residual":
        result = qual.verify_residual_rms_norm(device, dtype, backend, deferred)
    elif gate == "mamba":
        result = qual.verify_mamba_prefill_graph(device, dtype, policy, .05, .01)
    else:
        attention_boundary(device, dtype, backend, deferred, gate)
        result = {"parity": True}
    print("GATE PASS:", gate, json.dumps(result), flush=True)


def main():
    from fractions import Fraction
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["cpu", "tpu"], required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--gate", choices=["precision", "bc", "residual", "mamba", "csa", "hca"])
    p.add_argument("--precision", choices=["fp32", "fp64", "fp64_rne", "production"], default="fp32")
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
    if args.gate is not None:
        run_gate(args.gate, device, args.target)
        return
    if args.precision in ("fp64", "fp64_rne"):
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
                    if args.precision in ("fp64", "fp64_rne"):
                        fp = route(native_fp64)(xx, ww, eps=eps).cpu()
                        actual = route(fp64_rne_norm if args.precision == 'fp64_rne' else fp64_norm)(xx, ww, eps=eps).cpu()
                    else:
                        fp = route(native_fp32)(xx, ww, eps=eps).cpu()
                        actual = (route(rms_norm_fp32)(xx, ww, eps=eps) if args.precision == "production"
                                  else route(fp32_norm)(xx, ww, eps=eps)).cpu()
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
