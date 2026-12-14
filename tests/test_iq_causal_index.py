"""Causal compressed-index invariants; exercise the actual Fused definition."""
import unittest
import torch
from iq_durable_fixture import mixer


class CausalIndexTests(unittest.TestCase):
    def test_future_group_cannot_displace_negative_valid_score(self):
        torch.manual_seed(73)
        m=mixer(1).train()
        with torch.no_grad():
            for name in ('q_a_proj','index_q_proj','index_kv_proj'):
                getattr(m.core,name).weight.fill_(1.)
            m.core.index_weight_proj.weight.fill_(-1e6)
        x=torch.ones(1,8,8)
        q=torch.tensor([3]); target=torch.tensor([0]); retrieval=torch.ones(1)
        prefix,ref_aux=m(x[:,:4],q,target,retrieval)
        full,aux=m(x,q,target,retrieval)
        torch.testing.assert_close(aux,ref_aux,atol=0,rtol=0)
        torch.testing.assert_close(full[:,:4],prefix,atol=1e-6,rtol=1e-5)

    def test_unsupervised_query_without_visible_groups_is_finite(self):
        torch.manual_seed(74)
        m=mixer(1).train()
        x=torch.randn(1,8,8,requires_grad=True)
        y,aux=m(x,torch.tensor([0]),torch.tensor([0]),torch.zeros(1))
        torch.testing.assert_close(aux,torch.zeros_like(aux),atol=0,rtol=0)
        (y.square().mean()+aux.sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for p in m.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())


if __name__=='__main__':
    unittest.main()
