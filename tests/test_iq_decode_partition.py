"""Decode/prefill consistency and actual-chain observation regressions."""
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU
from iq_runtime.cache import IQSession, AttentionCache, HYBRID_PREFILL_TOKENS
from iq_runtime.model import (
    parallel_chunk,
    parallel_prefill,
    parallel_prefill_features,
    rotary_phase_prefix,
)
from tests.iq_durable_fixture import mixer


class RotaryPartitionTests(unittest.TestCase):
    def test_compensated_phase_and_all_split_points(self):
        initial = torch.full((1, 2, 3), .75, dtype=torch.float32)
        low = torch.zeros_like(initial)
        increments = torch.full((1, 8, 2, 3), 2**-26, dtype=torch.float32)
        zeros = torch.zeros_like(increments)
        expected = initial.double()[:, None] + increments.double().cumsum(1)
        actual = rotary_phase_prefix(initial, low, increments, zeros)
        torch.testing.assert_close(actual[0].double() + actual[1].double(), expected, atol=0, rtol=0)
        for split in range(1, increments.shape[1]):
            left = rotary_phase_prefix(initial, low, increments[:, :split], zeros[:, :split])
            right = rotary_phase_prefix(left[0][:, -1], left[1][:, -1], increments[:, split:], zeros[:, split:])
            for l, r, a in zip(left, right, actual):
                torch.testing.assert_close(torch.cat((l, r), 1), a, atol=0, rtol=0)
        compiled = torch.compile(rotary_phase_prefix, backend="aot_eager", fullgraph=True)
        for c, a in zip(compiled(initial, low, increments, zeros), actual):
            torch.testing.assert_close(c, a, atol=0, rtol=0)

    def test_phase_scan_gradient(self):
        initial = torch.zeros(1, 2, 3, requires_grad=True)
        increments = torch.full((1, 8, 2, 3), .015625, requires_grad=True)
        high, low = rotary_phase_prefix(initial, torch.zeros_like(initial), increments, torch.zeros_like(increments))
        (high + low).sum().backward()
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
                increment = angle_raw.float().tanh().double().unsqueeze(2) * dt.double().unsqueeze(-1)
                projected_increments.append(increment)
                _, state = parallel_prefill_features(model, piece, state, chunk_size=8, chunk_fn=observe)
            # Independently compute the real half-turn phase in FP64.
            increments = torch.cat(projected_increments, 1)
            expected = torch.remainder(increments.sum(1) + 1, 2) - 1
            actual = state.angle.double() + state.angle_low.double()
            torch.testing.assert_close(torch.remainder(actual - expected + 1, 2) - 1,
                                       torch.zeros_like(expected), atol=2e-12, rtol=0)
            return state, torch.cat(q_bank, 1), torch.cat(k_bank, 1)

        full, q, k = run(tuple(x.split(8, dim=1)))
        split, sq, sk = run(tuple(x[:, :510].split(8, dim=1)) + (x[:, 510:],))
        torch.testing.assert_close(q, sq, atol=0, rtol=0)
        torch.testing.assert_close(k, sk, atol=0, rtol=0)
        for field in ("angle", "angle_low"):
            torch.testing.assert_close(getattr(full, field), getattr(split, field), atol=0, rtol=0)
        torch.testing.assert_close(full.ssm, split.ssm, atol=2e-6, rtol=2e-5)


class DecodeObserverTests(unittest.TestCase):
    @torch.inference_mode()
    def test_hybrid_prefix_tiles_carry_state_across_layers(self):
        # Actual rank-four Mamba, separate CSA and HCA, with real compiled
        # Mamba subtiles and independent full-prefix model forward.
        from diagnostics.numerical_parity.synthetic_24 import Model, DEVICE, DTYPE
        model=Model(11,.65)
        model.blocks=nn.ModuleList([model.blocks[i] for i in (0,3,7)])
        ids=torch.randint(0,128,(259,),generator=torch.Generator().manual_seed(65)).tolist()
        trace=[]
        seen=[]
        torch.compiler.reset()
        session=IQSession(model,len(ids),DEVICE,DTYPE,parallel_prefill,CPUMamba3State,[4,8],
            trace=lambda event,**kw:trace.append((event,kw)),
            static_decode=True,compile_backend="eager",mamba_compile_backend="eager",
            mamba_prefill_compile_backend="eager",ssd_chunk_fn=parallel_chunk,prefill_tile_tokens=8)
        try:
            with patch.object(AttentionCache,"prefill",side_effect=AssertionError("dense production prefix")):
                actual=session.run(ids[:258],prefill_observer=lambda b,x,y:seen.append((b.i,x,y)))
            starts=[(kw["pos"],kw["layer"],kw["tokens"]) for event,kw in trace if event=="layer.start"]
            self.assertEqual(starts,[(pos,layer,min(HYBRID_PREFILL_TOKENS,258-pos))
                                    for pos in (0,128,256) for layer in (1,4,8)])
            self.assertEqual([i for i,_,_ in seen],[1,4,8])
            for (_,_,previous),(_,following,_) in zip(seen,seen[1:]):
                torch.testing.assert_close(previous,following,atol=0,rtol=0)
            for t,logits in ((258,actual),(259,session.run([ids[-1]]))):
                hidden,_=model(torch.tensor([ids[:t]]),torch.tensor([t-1]),torch.zeros(1,dtype=torch.long),torch.zeros(1))
                expected=F.linear(hidden[:,-1],model.head).float().squeeze(0)
                torch.testing.assert_close(logits,expected,atol=.05,rtol=.01)
                self.assertEqual(logits.argmax().item(),expected.argmax().item())
            session.check_storage()
            self.assertEqual(session.pos,259)
            csa=session.states[4].csa; hca=session.states[8].hca
            assert csa is not None and hca is not None
            self.assertEqual(csa.count,259//4)
            self.assertEqual(hca.count,259//128)
        finally:
            session.close()
            torch.compiler.reset()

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
            for name in ("angle", "angle_low", "ssm", "ssm_low", "k", "v"):
                torch.testing.assert_close(getattr(a.states[1], name), getattr(b.states[1], name), atol=0, rtol=0)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
