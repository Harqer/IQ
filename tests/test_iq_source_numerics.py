"""Independent numerical regressions for the MIMO/CSA/HCA source audit."""
import unittest

import torch

from iq_model.state.mamba3_cpu import trapezoid_state_sum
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
