"""Independent numerical regressions for the MIMO/CSA/HCA source audit."""
import unittest

import torch

from iq_model.state.mamba3_cpu import trapezoid_state_sum
from iq_model.state.ssd_decay import (
    affine_decay_apply, affine_decay_normalize, affine_decay_from_log, apply_decay_factors,
)
from iq_runtime.cache import (
    chronological_ring_positions, chronological_topk, fixed_ssd_chunk,
    fused_attention_values, stable_topk,
)
from iq_runtime.model import parallel_chunk


class StateFirstTests(unittest.TestCase):
    def test_cancellation_readout_equals_committed_state(self):
        # Former distributed readout: (2**24 + 1) + (-2**24) -> 0.
        # The actual stored state is [0, 1], so every rank's readout is 1.
        q = torch.ones(1, 1, 4, 1, 2)
        k = torch.zeros_like(q)
        k[:, :, 0, :, 0] = -(2**24)
        v = torch.ones(1, 1, 1, 1)
        prev_k = torch.zeros(1, 4, 1, 2)
        prev_v = torch.zeros(1, 1, 1)
        state = torch.tensor([[[[float(2**24), 1.0]]]])
        decay = torch.zeros(1, 1, 1)
        beta = torch.zeros_like(decay)
        gamma = torch.ones_like(decay)
        rank = torch.tensor([[[1.0], [0.0], [0.0], [0.0]]])
        args = q, k, v, prev_k, prev_v, state, decay, beta, gamma, rank
        old = (state.sum(-1) - 2**24)
        self.assertEqual(old.item(), 0)
        for out, final in (parallel_chunk(*args), fixed_ssd_chunk(parallel_chunk, 8, *args)):
            torch.testing.assert_close(final, torch.tensor([[[[0., 1.]]]]), atol=0, rtol=0)
            torch.testing.assert_close(out, torch.ones_like(out), atol=0, rtol=0)

    def test_compensated_terms_survive_affine_prefix_and_padding(self):
        # The second transition applies -2**24 + 2**24 + 1.
        # A prematurely rounded (current + previous) would erase 1.
        q = torch.ones(1, 2, 4, 1, 1)
        k = torch.zeros_like(q)
        k[:, 0, 0, :, 0] = 1
        k[:, 1, 0, :, 0] = 2**24
        v = torch.ones(1, 2, 1, 1)
        prev_k = torch.zeros(1, 4, 1, 1)
        prev_v = torch.zeros(1, 1, 1)
        state = torch.full((1, 1, 1, 1), float(-(2**24)))
        decay = torch.zeros(1, 2, 1)
        beta = torch.tensor([[[0.], [1.]]])
        gamma = beta.clone()
        rank = torch.tensor([[[1.], [0.], [0.], [0.]]])
        args = q, k, v, prev_k, prev_v, state, decay, beta, gamma, rank
        expected = torch.tensor([-(2**24), 1.]).reshape(1, 2, 1, 1, 1).expand_as(q)
        for out, final in (parallel_chunk(*args), fixed_ssd_chunk(parallel_chunk, 8, *args)):
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            torch.testing.assert_close(final, torch.ones_like(final), atol=0, rtol=0)
        one = torch.tensor(1.)
        large = torch.tensor(float(2**24))
        torch.testing.assert_close(trapezoid_state_sum(large, one, -large), one, atol=0, rtol=0)

    def test_composed_decay_does_not_underflow_before_state_scaling(self):
        # Each alpha is representable; their FP32 product is zero. The
        # mathematically correct state is normal FP32, not zero.
        from tests.test_iq_durable_decay import DecayTests
        q = torch.ones(1,4,4,1,1)
        k = torch.zeros_like(q)
        v = torch.zeros(1,4,1,1)
        initial = torch.full((1,1,1,1),2.0**100)
        log_a = torch.tensor([[[0.],[0.],[-60.],[-60.]]])
        zero = torch.zeros_like(log_a)
        args = (q,k,v,k[:,0],v[:,0],initial,log_a,zero,zero,
                torch.ones(1,4,1))
        self.assertEqual(log_a[:,2:].exp().prod().item(),0.)
        expected,expected_state = DecayTests.oracle(*args)
        self.assertGreater(expected_state.item(),torch.finfo(torch.float32).tiny)
        compiled = torch.compile(parallel_chunk,backend='aot_eager',fullgraph=True,dynamic=False)
        for fn in (parallel_chunk,compiled):
            for padded in (False,True):
                out,state = fixed_ssd_chunk(fn,8,*args) if padded else fn(*args)
                torch.testing.assert_close(out,expected,atol=0,rtol=3e-7)
                torch.testing.assert_close(state,expected_state,atol=0,rtol=3e-7)

    def test_decay_scaled_product_across_binary32_exponent_range(self):
        # Exact power-of-two scaling, including zero, ordinary and
        # subnormal decays. No FP64 is used in the production implementation.
        powers = torch.tensor([0,-20,-48,-90,-126,-149])
        alpha = torch.pow(2.,powers.float())
        alpha = torch.cat((alpha,torch.zeros(1)))
        a = alpha[:,None]
        b = alpha[None,:]
        m1,s1 = affine_decay_normalize(a,torch.zeros_like(a,dtype=torch.int32),steps=3)
        m2,s2 = affine_decay_normalize(b,torch.zeros_like(b,dtype=torch.int32),steps=3)
        m,s = affine_decay_normalize(m1*m2,s1+s2)
        for exponent in (-100,0,100,125):
            x = torch.full_like(m,2.0**exponent)
            actual = affine_decay_apply(m,s,x)
            expected = (a.double()*b.double()*x.double()).float()
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_leaf_decay_and_beta_do_not_underflow_before_scaling(self):
        log_a = torch.tensor([-110., -120., -140., -170., -199.])
        x = torch.full_like(log_a, 2.0**125)
        decay, _, _ = affine_decay_from_log(log_a)
        result = apply_decay_factors(decay, x)
        expected = (log_a.double().exp()*x.double()).float()
        self.assertEqual(log_a[0].exp().item(), 0.)
        self.assertGreater(expected[0].item(), torch.finfo(torch.float32).tiny)
        torch.testing.assert_close(result, expected, atol=0, rtol=2e-6)
        # The same scaling primitive is used for the actual beta coefficient
        # and recurrent initial-state multiplier, not just the SSD scan.
        ordinary = torch.linspace(-80, 0, 81)
        x2 = torch.linspace(.125, 4, 81)
        factors, _, _ = affine_decay_from_log(ordinary)
        torch.testing.assert_close(apply_decay_factors(factors, x2),
                                   ordinary.exp()*x2, atol=0, rtol=0)
        a = torch.tensor(-110., requires_grad=True)
        factors, _, _ = affine_decay_from_log(a)
        scaled = apply_decay_factors(factors, torch.tensor(2.0**100))
        grad, = torch.autograd.grad(scaled, a)
        expected_grad = (a.detach().double().exp()*2.0**100).float()
        torch.testing.assert_close(grad, expected_grad, atol=0, rtol=2e-6)

    def test_leaf_decay_range_reduction_across_exponents(self):
        log_a = (torch.arange(-51200,-20479,dtype=torch.float32)/256)[:,None]
        x = torch.tensor([2.**-140,2.**-100,1.,2.**50,2.**100,2.**125,
                          torch.finfo(torch.float32).max])[None,:]
        decay, _, _ = affine_decay_from_log(log_a)
        actual = apply_decay_factors(decay,x)
        expected = (log_a.double().exp()*x.double()).float()
        # Permit binary32 rounding at the subnormal boundary, but never a
        # premature zero when a normal output is mathematically possible.
        torch.testing.assert_close(actual,expected,atol=2.**-149,rtol=1e-6)
        self.assertFalse(bool(((expected>=torch.finfo(torch.float32).tiny)&(actual==0)).any()))

    def test_extreme_leaf_with_nonzero_state_and_fixed_padding(self):
        from tests.test_iq_durable_decay import DecayTests
        q = torch.ones(1,3,4,1,1)
        k = torch.zeros_like(q)
        v = torch.zeros(1,3,1,1)
        log_a = torch.tensor([[[-110.],[-10.],[0.]]])
        initial = torch.full((1,1,1,1),2.0**100)
        zero = torch.zeros_like(log_a)
        args = (q,k,v,k[:,0],v[:,0],initial,log_a,zero,zero,torch.ones(1,4,1))
        expected = DecayTests.oracle(*args)
        compiled = torch.compile(parallel_chunk,backend='aot_eager',fullgraph=True,dynamic=False)
        for fn in (parallel_chunk,compiled):
            for actual,ref in zip(fixed_ssd_chunk(fn,8,*args),expected):
                torch.testing.assert_close(actual,ref,atol=0,rtol=2e-6)

    def test_bulk_hardware_probe_on_cpu(self):
        from iq_runtime.qualification import verify_ssd_state_arithmetic
        for dtype in (torch.bfloat16,torch.float16):
            result=verify_ssd_state_arithmetic(torch.device('cpu'),dtype,'aot_eager',False)
            self.assertEqual(result,{'eager':True,'compiled':True,'cancellation':True,'scaled_decay':True,'leaf_decay':True,'boundary_carry':True})

    @torch.inference_mode()
    def test_full_production_ssd_geometry_against_fp64_oracle(self):
        from tests.test_iq_durable_decay import DecayTests
        g = torch.Generator().manual_seed(314)
        r,n,s,p = 4,64,128,64
        def bf(*shape):
            return (torch.randn(shape,generator=g)*.2).bfloat16()
        for b,t in ((1,8),(1,16),(1,32),(4,8)):
            with self.subTest(batch=b,tile=t):
                args = (
                    bf(b,t,r,n,s), bf(b,t,r,n,s), bf(b,t,n,p), bf(b,r,n,s),
                    bf(b,n,p), torch.randn(b,n,p,s,generator=g)*.2,
                    -torch.rand(b,t,n,generator=g), torch.rand(b,t,n,generator=g)*.1,
                    torch.rand(b,t,n,generator=g)*.1, bf(n,r,p),
                )
                actual = parallel_chunk(*args)
                expected = DecayTests.oracle(*args)
                for a,e in zip(actual,expected):
                    torch.testing.assert_close(a,e,atol=1e-5,rtol=2e-5)

    def test_full_geometry_training_gradient(self):
        from tests.test_iq_durable_decay import DecayTests
        g = torch.Generator().manual_seed(315)
        b,t,r,n,s,p = 1,8,4,64,128,64
        def sample(*shape):
            return (torch.randn(shape,generator=g)*.125).requires_grad_()
        args = (
            sample(b,t,r,n,s),sample(b,t,r,n,s),sample(b,t,n,p),
            sample(b,r,n,s),sample(b,n,p),sample(b,n,p,s),
            (-torch.rand(b,t,n,generator=g)).requires_grad_(),
            sample(b,t,n),sample(b,t,n),sample(n,r,p),
        )
        out,state = parallel_chunk(*args)
        actual = torch.autograd.grad(out.square().mean()+state.square().mean(),args)
        out,state = DecayTests.oracle(*args)
        expected = torch.autograd.grad(out.square().mean()+state.square().mean(),args)
        for a,e in zip(actual,expected):
            # Mean loss gradients are small; use a relative bound and a small
            # absolute budget rather than the forward-state tolerance.
            torch.testing.assert_close(a,e,atol=1e-9,rtol=2e-5)

    def test_head_tiling_matches_independent_double_oracle_and_gradients(self):
        from tests.test_iq_durable_decay import DecayTests
        g = torch.Generator().manual_seed(13)
        b, t, r, n, s, p = 2, 7, 4, 19, 5, 3
        def sample(*shape):
            return (torch.randn(shape, generator=g) * .2).requires_grad_()
        args = (
            sample(b,t,r,n,s), sample(b,t,r,n,s), sample(b,t,n,p),
            sample(b,r,n,s), sample(b,n,p), sample(b,n,p,s),
            (-torch.rand(b,t,n,generator=g)).requires_grad_(),
            sample(b,t,n), sample(b,t,n), sample(n,r,p),
        )
        out, state = parallel_chunk(*args)
        expected, expected_state = DecayTests.oracle(*args)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(state, expected_state, atol=1e-6, rtol=2e-5)
        actual = torch.autograd.grad(out.square().sum()+state.square().sum(), args)
        reference = torch.autograd.grad(expected.square().sum()+expected_state.square().sum(), args)
        for a, e in zip(actual, reference):
            torch.testing.assert_close(a, e, atol=1e-6, rtol=2e-5)


class AttentionOrderingTests(unittest.TestCase):
    def test_chronological_selection_preserves_membership_and_ties(self):
        scores = torch.tensor([[3., 8., 4., 8., -torch.inf, -torch.inf],
                               [0., 0., -torch.inf, -torch.inf, -torch.inf, -torch.inf]])
        for k in range(scores.shape[-1]+1):
            expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
            torch.testing.assert_close(stable_topk(scores, k), expected, atol=0, rtol=0)
            torch.testing.assert_close(chronological_topk(scores, k), expected.sort(-1).values, atol=0, rtol=0)

    def test_ring_order_for_all_positions_through_512(self):
        window = 128
        for pos in range(512):
            slots = chronological_ring_positions(torch.tensor([pos]), window, torch.device('cpu'))
            expected = torch.tensor([(max(0,pos+1-window)+i)%window for i in range(window)])
            torch.testing.assert_close(slots, expected, atol=0, rtol=0)

    def test_same_operands_single_and_multiple_query_bf16(self):
        # Seeds expose different BF16 midpoint rounding with the former packed
        # one-token GEMM on PyTorch 2.13. Never compare with a relaxed tolerance.
        for seed in (119, 126):
            g = torch.Generator().manual_seed(seed)
            def rand(*shape):
                return torch.randn(shape, generator=g).bfloat16()
            q = rand(1,1,8,64)
            local = rand(1,128,64)
            csa = rand(1,1,127,64)
            hca = rand(1,3,64)
            sinks = rand(8).float()
            lm = torch.ones(128,dtype=torch.bool)
            cm = torch.ones(1,1,1,127,dtype=torch.bool)
            hm = torch.ones(3,dtype=torch.bool)
            decoded = fused_attention_values(q,local,csa,hca,lm,cm,hm,sinks,1/8)
            prefilled = fused_attention_values(q.repeat(1,2,1,1),local,csa.repeat(1,2,1,1),
                                               hca,lm,cm.expand(1,2,1,127),hm,sinks,1/8)
            torch.testing.assert_close(decoded,prefilled[:,:1],atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
