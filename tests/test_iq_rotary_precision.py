"""Independent phase and inactive-state storage oracles; CPU only."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from iq_model.state.mamba3_cpu import (
    CPUConfig,
    CPUMamba3State,
    Mamba3CPU,
    project_mamba_inputs,
)
from iq_model.state.rotary_phase import (
    phase_advance,
    phase_center,
    phase_difference,
    phase_sincos,
    rotary_increment,
    rotary_phase_prefix,
)
from iq_runtime.model import parallel_chunk, parallel_prefill
from iq_runtime.persistence import (
    load_session_archive,
    read_session,
    restore_session,
    save_session,
    slots,
    write_session_archive,
)


def _repeat_phase(hi: torch.Tensor, lo: torch.Tensor, ih: torch.Tensor,
                  il: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    for _ in range(count):
        hi, lo = phase_advance(hi, lo, ih, il)
    return hi, lo


class RotaryPrecisionTests(unittest.TestCase):
    def test_million_sequential_phase_updates(self):
        # Exact binary64 dyadic oracle: low increments would vanish in
        # an unbounded single-word FP32 cumulative phase.
        h = torch.tensor([.75, -.75, 0., .125])
        l = torch.zeros_like(h)
        ih = torch.tensor([.03125, -.03125, 0., .125])
        il = torch.tensor([2.**-30, -2.**-30, 2.**-35, -2.**-29])
        count = 1_000_000
        # Newer PyTorch builds omit TorchScript. Execute the identical
        # million sequential updates eagerly there, never skip or shorten.
        script = getattr(torch.jit, "script", None)
        compiled = script(_repeat_phase) if script else _repeat_phase
        a, b = compiled(h, l, ih, il, count)
        expected = torch.remainder(h.double() + count * (ih.double() + il.double()) + 1, 2) - 1
        torch.testing.assert_close(a.double() + b.double(), expected, atol=0, rtol=0)

    def test_full_head_geometry_and_adversarial_product(self):
        gen = torch.Generator().manual_seed(611)
        h = torch.zeros(1, 64, 32)
        l = torch.zeros_like(h)
        raw = torch.randn(1, 128, 1, 32, generator=gen)
        dt = torch.rand(1, 128, 64, 1, generator=gen) * 128
        # Explicitly include very large finite products and a hidden tail.
        raw[:, 0] = .1234567
        dt[:, 0] = 2.**24 + 2.
        ih, il = rotary_increment(raw, dt)
        reference = raw.tanh().double() * dt.double()
        reference = torch.remainder(reference + 1, 2) - 1
        expected = torch.remainder(reference.cumsum(1) + 1, 2) - 1
        ah, al = rotary_phase_prefix(h, l, ih, il)
        actual = ah.double() + al.double()
        torch.testing.assert_close(torch.remainder(actual-expected+1, 2)-1,
                                   torch.zeros_like(expected), atol=2e-12, rtol=0)
        self.assertTrue(bool(((actual >= -1) & (actual < 1)).all()))
        cos, sin = phase_sincos(ah, al)
        torch.testing.assert_close(cos.double(), (expected*math.pi).cos(), atol=1.2e-7, rtol=0)
        torch.testing.assert_close(sin.double(), (expected*math.pi).sin(), atol=1.2e-7, rtol=0)
        torch.testing.assert_close(cos.square()+sin.square(), torch.ones_like(cos), atol=2.4e-7, rtol=0)
        for start in range(0, 128, 8):
            ch, cl = rotary_phase_prefix(h, l, ih[:, start:start+8], il[:, start:start+8])
            torch.testing.assert_close(ch, ah[:, start:start+8], atol=0, rtol=0)
            torch.testing.assert_close(cl, al[:, start:start+8], atol=0, rtol=0)
            h, l = ch[:, -1], cl[:, -1]

    @torch.inference_mode()
    def test_full_mimo_mixer_prefill_decode_and_phase(self):
        cfg=CPUConfig(2048,24,d_state=128,headdim=64,mimo_rank=4,rope_fraction=.5,chunk_size=8)
        gen=torch.Generator().manual_seed(997)
        mixer=Mamba3CPU(cfg,dtype=torch.bfloat16,device='cpu').eval()
        for weight in (mixer.core.in_proj.weight,mixer.core.out_proj.weight):
            weight.copy_(torch.randn(weight.shape,generator=gen)*.015625)
        x=(torch.randn(1,9,2048,generator=gen)*.25).bfloat16()
        projected=project_mamba_inputs(mixer.core.in_proj,x)
        per_token=torch.stack([project_mamba_inputs(mixer.core.in_proj,t) for t in x.unbind(1)],1)
        torch.testing.assert_close(projected,per_token,atol=0,rtol=0)
        initial=CPUMamba3State.create(1,cfg)
        initial.angle.fill_(.99999)
        initial.angle_low.fill_(2.**-27)
        full, final=parallel_prefill(mixer,x,initial.clone_state(),chunk_size=8)
        state=initial.clone_state()
        outputs=[]
        for token in x.unbind(1):
            out,state=mixer.step(token,state)
            outputs.append(out)
        torch.testing.assert_close(torch.stack(outputs,1),full,atol=.05,rtol=.01)
        torch.testing.assert_close(state.angle,final.angle,atol=0,rtol=0)
        torch.testing.assert_close(state.angle_low,final.angle_low,atol=0,rtol=0)
        torch.testing.assert_close(state.k,final.k,atol=0,rtol=0)
        self.assertEqual(tuple(final.ssm.shape),(1,64,64,128))
        torch.testing.assert_close(state.ssm,final.ssm,atol=1e-5,rtol=2e-5)

    def test_exact_quadrants_and_gradient_through_wrap(self):
        h = torch.tensor([-1., -.5, 0., .5, 1.])
        h, l = phase_center(h, torch.zeros_like(h))
        c, s = phase_sincos(h, l)
        torch.testing.assert_close(c, torch.tensor([-1., 0., 1., 0., -1.]), atol=0, rtol=0)
        torch.testing.assert_close(s, torch.tensor([0., -1., 0., 1., 0.]), atol=0, rtol=0)
        # Seam-adjacent states are close in radians, not two half-turns apart.
        delta = phase_difference(torch.tensor([1.]), torch.tensor([-2.**-26]),
                                 torch.tensor([-1.]), torch.tensor([2.**-26]))
        torch.testing.assert_close(delta.double(),torch.tensor([-math.pi*2.**-25],dtype=torch.float64),
                                   atol=3e-15,rtol=0)
        h = torch.tensor([.995, -.995, .5, -.5])
        inc = torch.tensor([.03, -.03, 2.**-25, -2.**-25], requires_grad=True)
        ah, al = phase_advance(h, torch.zeros_like(h), inc, torch.zeros_like(inc))
        c, s = phase_sincos(ah, al)
        grad, = torch.autograd.grad((c + s).sum(), inc)
        ref = (h.double()+inc.detach().double())*math.pi
        torch.testing.assert_close(grad.double(), math.pi*(ref.cos()-ref.sin()), atol=7e-7, rtol=2e-7)


class StateStorageTests(unittest.TestCase):
    def test_full_geometry_lossless_archive_and_expanded_bound(self):
        cfg = CPUConfig(2048, 24, d_state=128, headdim=64, mimo_rank=4, rope_fraction=.5)
        state = CPUMamba3State.create(1,cfg)
        gen = torch.Generator().manual_seed(333)
        state.ssm.copy_(torch.randn(state.ssm.shape,generator=gen))
        state.ssm_low.copy_(torch.randn(state.ssm_low.shape,generator=gen)*2.**-30)
        state.angle_low.fill_(2.**-36)
        # Include negative zero: compare the complete floating-point bit patterns.
        state.ssm.flatten()[0] = -0.
        data = {name: getattr(state,name) for name in
                ('angle','angle_low','ssm','ssm_low','k','v')}
        with tempfile.TemporaryDirectory() as folder:
            raw, packed = Path(folder)/'raw.pt', Path(folder)/'compressed.pt'
            torch.save(data,raw)
            write_session_archive(data,packed)
            self.assertLess(packed.stat().st_size, raw.stat().st_size)
            restored=load_session_archive(packed,raw.stat().st_size+4096)
            for key,value in data.items():
                dtype=torch.int32 if value.dtype==torch.float32 else torch.int16
                self.assertTrue(torch.equal(restored[key].view(dtype),value.view(dtype)),key)
            with self.assertRaisesRegex(ValueError,'oversized'):
                load_session_archive(packed,packed.stat().st_size)

    def test_session_roundtrip_and_exact_replay_from_checkpoint(self):
        cfg = CPUConfig(2048, 24, d_state=128, headdim=64, mimo_rank=4, rope_fraction=.5)
        state = CPUMamba3State.create(1, cfg)
        restored = CPUMamba3State.create(1, cfg)
        state.angle.fill_(.75)
        state.angle_low.fill_(2.**-26)
        state.ssm.fill_(32768.)
        state.ssm_low.fill_(2.**-9)
        source = SimpleNamespace(valid=True, states={1: state}, position=2, pos=2, capacity=4)
        target = SimpleNamespace(valid=True, states={1: restored}, pos=0, capacity=4)
        ids, generated = [7, 8], [9]
        records = [{'id': 9, 'index': 1, 'cache_position': 2, 'logprob': -1.}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'session.pt'
            save_session(source, ids, generated, records, 'key', path)
            saved = read_session(path, 'key', ids, generated, 2, max_bytes=16*1024**2)
            restore_session(target, saved)
            self.assertEqual(target.pos, source.pos)
            for (name, original), (_, actual) in zip(slots(source), slots(target), strict=True):
                torch.testing.assert_close(actual, original, atol=0, rtol=0, msg=name)
        # Retaining both words is sufficient to replay the next affine update.
        # Losing even the low word breaks the independently computed result.
        q=torch.ones(1,1,4,64,128)
        k=torch.zeros_like(q); k[:,:,0]=-32768.
        v=torch.ones(1,1,64,64)
        zeros=torch.zeros(1,1,64)
        w=torch.zeros(64,4,64); w[:,0]=1
        def replay(s):
            return parallel_chunk(q,k,v,s.k,s.v,s.ssm,zeros,zeros,torch.ones_like(zeros),w,s.ssm_low)
        exact = replay(state)
        actual = replay(restored)
        for a,b in zip(actual,exact,strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(actual[1], torch.full_like(actual[1],2.**-9), atol=0,rtol=0)
        torch.testing.assert_close(actual[0], torch.full_like(actual[0],.25), atol=0,rtol=0)

    def test_full_geometry_quantized_state_is_not_a_safe_replacement(self):
        # An exact checkpoint followed by a cancelling update exposes the
        # recurrent residual. Compare BF16, FP16 and symmetric INT8 candidates.
        b,r,n,p,s=1,4,64,64,128
        hi=torch.full((b,n,p,s),32768.)
        low=torch.full_like(hi,2.**-25)
        low[...,1]=2.**-20*(1+2.**-12)
        low[...,2]=2.**-10
        q=torch.ones(b,1,r,n,s)
        k=torch.zeros_like(q); k[:,:,0]=-32768.
        v=torch.ones(b,1,n,p)
        dt=torch.zeros(b,1,n); gamma=torch.ones_like(dt)
        w=torch.zeros(n,r,p); w[:,0]=1
        def update(carry):
            return parallel_chunk(q,k,v,k[:,0]*0,v[:,0]*0,hi,dt,dt,gamma,w,carry)[1]
        expected=update(low)
        torch.testing.assert_close(expected,low,atol=0,rtol=0)
        scale=low.abs().amax(-1,keepdim=True)/127
        candidates=(low.bfloat16().float(),low.half().float(),
                    (low/scale).round().clamp(-127,127)*scale)
        for candidate in candidates:
            self.assertFalse(torch.equal(update(candidate),expected))


if __name__ == '__main__':
    unittest.main()
