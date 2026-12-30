"""Decode/prefill consistency and actual-chain observation regressions."""
import math
import types
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU
from iq_runtime.cache import IQSession
from iq_runtime.model import parallel_chunk, parallel_prefill, parallel_prefill_features, rotary_phase_prefix
from tests.iq_durable_fixture import mixer


class RotaryPartitionTests(unittest.TestCase):
    def test_nonassociative_fp32_phase_and_all_split_points(self):
        initial = torch.full((1, 2, 3), 8.0, dtype=torch.float32)
        increments = torch.full((1, 8, 2, 3), 2**-21, dtype=torch.float32)
        # At 8, each increment is a half ULP and rounds back to 8.
        # Adding a cumulative sum instead rounds to a different phase.
        expected = initial[:, None].expand_as(increments)
        old = initial[:, None] + increments.cumsum(dim=1)
        self.assertFalse(torch.equal(old, expected))
        actual = rotary_phase_prefix(initial, increments)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for split in range(1, increments.shape[1]):
            left = rotary_phase_prefix(initial, increments[:, :split])
            right = rotary_phase_prefix(left[:, -1], increments[:, split:])
            torch.testing.assert_close(torch.cat((left, right), 1), actual, atol=0, rtol=0)
        compiled = torch.compile(rotary_phase_prefix, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(initial, increments), actual, atol=0, rtol=0)

    def test_phase_scan_gradient(self):
        initial = torch.zeros(1, 2, 3, requires_grad=True)
        increments = torch.ones(1, 8, 2, 3, requires_grad=True)
        angles = rotary_phase_prefix(initial, increments)
        angles.sum().backward()
        torch.testing.assert_close(initial.grad, torch.full_like(initial, 8))
        expected = torch.arange(8, 0, -1, dtype=increments.dtype).reshape(1, 8, 1, 1)
        torch.testing.assert_close(increments.grad, expected.expand_as(increments))

    @torch.inference_mode()
    def test_real_bf16_projection_across_510_token_boundary(self):
        cfg = CPUConfig(64, 24, d_state=32, headdim=16, mimo_rank=4, chunk_size=8)
        generator = torch.Generator().manual_seed(1)
        model = Mamba3CPU(cfg, dtype=torch.bfloat16, device="cpu").eval()
        for weight in (model.core.in_proj.weight, model.core.out_proj.weight):
            weight.copy_(torch.randn(weight.shape, generator=generator).mul(.15))
        x = torch.randn((1, 512, cfg.d_model), generator=generator).bfloat16()

        def run(pieces: tuple[torch.Tensor, ...]):
            state = CPUMamba3State.create(1, cfg, kv_dtype=x.dtype)
            q_bank: list[torch.Tensor] = []
            k_bank: list[torch.Tensor] = []
            projected_increments: list[torch.Tensor] = []

            def observe(*args):
                q_bank.append(args[0].clone())
                k_bank.append(args[1].clone())
                return parallel_chunk(*args)

            for piece in pieces:
                core = model.core
                n, s, r = cfg.nheads, cfg.d_state, cfg.mimo_rank
                projected = core.in_proj(piece)
                _, _, _, _, dt_raw, _, _, angle_raw = projected.split(
                    [core.d_inner, core.d_inner, s*r, s*r, n, n, n, core.num_rope_angles], -1
                )
                logits = dt_raw.float() + core.dt_bias
                # Canonical pointwise activation geometry, independently
                # evaluated in complete 64-lane blocks, without using the
                # runtime helper. Validate the underlying real equation too.
                flat = logits.flatten()
                padded = torch.cat((flat, flat.new_zeros((-flat.numel()) % 64)))
                dt = F.softplus(padded)[:flat.numel()].reshape_as(logits)
                real_dt = torch.logaddexp(torch.zeros_like(logits,dtype=torch.float64),logits.double())
                torch.testing.assert_close(dt.double(),real_dt,atol=0,rtol=2e-7)
                increment = angle_raw.float().tanh().unsqueeze(2) * dt.unsqueeze(-1) * math.pi
                projected_increments.append(increment)
                _, state = parallel_prefill_features(model, piece, state, chunk_size=8, chunk_fn=observe)
            # Independently verify sequential FP32 accumulation of the actual
            # increments for this partition using the same canonical
            # independent activation geometry.
            increments = torch.cat(projected_increments, 1)
            expected = np.add.accumulate(increments.numpy(), axis=1)[:, -1].copy()
            torch.testing.assert_close(state.angle, torch.from_numpy(expected), atol=0, rtol=0)
            return state, torch.cat(q_bank, 1), torch.cat(k_bank, 1)

        full, q, k = run(tuple(x.split(8, dim=1)))
        split, sq, sk = run(tuple(x[:, :510].split(8, dim=1)) + (x[:, 510:],))
        torch.testing.assert_close(q, sq, atol=0, rtol=0)
        torch.testing.assert_close(k, sk, atol=0, rtol=0)
        torch.testing.assert_close(full.ssm, split.ssm, atol=2e-6, rtol=2e-5)


class DecodeObserverTests(unittest.TestCase):
    @torch.inference_mode()
    def test_actual_chain_observer_preserves_compiled_decode_and_cache(self):
        torch.manual_seed(17)
        blocks = []
        for i in (1, 4, 8):
            b = nn.Module()
            setattr(b, "i", i)
            if i == 1:
                b.mixer = Mamba3CPU(CPUConfig(8, 1, d_state=8, headdim=4), dtype=torch.float32, device="cpu").eval()
                for weight in (b.mixer.core.in_proj.weight, b.mixer.core.out_proj.weight):
                    weight.copy_(torch.randn_like(weight) * .1)
            else:
                b.mixer = mixer(2, "csa" if i == 4 else "hca")
            for name, value in (
                ("norm_weight", torch.ones(8)), ("norm2_weight", torch.ones(8)),
                ("mlp_fc1_weight", torch.randn(16, 8) * .1), ("mlp_fc2_weight", torch.randn(8, 8) * .1),
            ):
                b.register_buffer(name, value)
            blocks.append(b)
        model = types.SimpleNamespace(
            blocks=blocks, embedding=torch.randn(32, 8) * .1,
            head=torch.randn(32, 8) * .1, final_norm=torch.ones(8),
        )

        def new():
            return IQSession(
                model, 32, torch.device("cpu"), torch.float32, parallel_prefill,
                CPUMamba3State, [4, 8], static_decode=True, compile_backend="eager",
                mamba_compile_backend="eager", prefill_tile_tokens=8,
            )

        a, b = new(), new()
        seen: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        try:
            with self.assertRaisesRegex(ValueError, "initialized dense session"):
                b.run([1], decode_observer=lambda *_: None)
            prefix = [1, 2, 3, 4, 5, 6, 7]
            torch.testing.assert_close(a.run(prefix), b.run(prefix), atol=0, rtol=0)
            expected = a.run([8])
            actual = b.run([8], decode_observer=lambda layer, x, y: seen.append((layer.i, x, y)))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual([i for i, _, _ in seen], [1, 4, 8])
            self.assertEqual(a.pos, b.pos)
            self.assertEqual(a.bytes(), b.bytes())
            torch.testing.assert_close(seen[0][1], model.embedding[torch.tensor([[8]])], atol=0, rtol=0)
            for previous, current in zip(seen, seen[1:]):
                torch.testing.assert_close(previous[2], current[1], atol=0, rtol=0)
            for name in ("angle", "ssm", "ssm_low", "k", "v"):
                torch.testing.assert_close(getattr(a.states[1], name), getattr(b.states[1], name), atol=0, rtol=0)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
