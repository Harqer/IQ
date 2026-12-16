"""Native reduction/packing invariants, not hardware timing tests."""
import unittest
from unittest.mock import patch
import torch
from iq_runtime.cache import fused_attention_values, IQSession
from iq_runtime.backend import compile_inference_graph


def reference(q,keys,csa,hca,lm,cm,hm,sinks,scale):
    sl=torch.einsum('bqhd,bkd->bqhk',q.float(),keys.float())*scale
    if lm is not None: sl=sl.masked_fill(~lm,-torch.inf)
    sc=(torch.einsum('bqhd,bqkd->bqhk',q.float(),csa.float())*scale).masked_fill(~cm,-torch.inf)
    sh=(torch.einsum('bqhd,bkd->bqhk',q.float(),hca.float())*scale).masked_fill(~hm,-torch.inf)
    sink=sinks.float()[None,None,:,None].expand(q.shape[0],q.shape[1],-1,1)
    wl,wc,wh,_=torch.cat((sl,sc,sh,sink),-1).softmax(-1).to(keys.dtype).split((keys.shape[1],csa.shape[2],hca.shape[1],1),-1)
    return (torch.einsum('bqhk,bkd->bqhd',wl.float(),keys.float())+
            torch.einsum('bqhk,bqkd->bqhd',wc.float(),csa.float())+
            torch.einsum('bqhk,bkd->bqhd',wh.float(),hca.float())).to(keys.dtype)


class ReductionTests(unittest.TestCase):
    def test_decode_bank_matches_independent_three_pool_oracle(self):
        torch.manual_seed(83)
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for nc,nh in ((0,0),(3,0),(0,4),(7,3),(64,17)):
                q=torch.randn(2,1,4,16).to(dtype); keys=torch.randn(2,13,16).to(dtype)
                csa=torch.randn(2,1,nc,16).to(dtype); hca=torch.randn(2,nh,16).to(dtype)
                cm=torch.rand(2,1,1,nc)>.5; hm=torch.rand(nh)>.5; sinks=torch.randn(4)
                for lm in (None,torch.rand(13)>.5,torch.zeros(13,dtype=torch.bool)):
                    args=(q,keys,csa,hca,lm,cm,hm,sinks,.25)
                    expected=reference(*args)
                    with patch.object(torch,'bmm',wraps=torch.bmm) as bmm:
                        actual=fused_attention_values(*args)
                    self.assertEqual(bmm.call_count,2)
                    self.assertEqual(tuple(bmm.call_args_list[0].args[1].shape),(2,16,13+nc+nh))
                    # BF16/FP16 output storage rounding may differ at a boundary
                    # after FP32 GEMM accumulation order changes.
                    tol=2e-6 if dtype==torch.float32 else torch.finfo(dtype).eps
                    torch.testing.assert_close(actual,expected,atol=tol,rtol=tol)
                # All values masked: only the learned sink participates.
                actual=fused_attention_values(q,keys,csa,hca,torch.zeros(13,dtype=torch.bool),torch.zeros_like(cm),torch.zeros_like(hm),sinks,.25)
                self.assertTrue(torch.equal(actual,torch.zeros_like(q)))

    def test_fullgraph_and_gradients(self):
        torch.manual_seed(93)
        q=torch.randn(1,1,3,8,requires_grad=True); keys=torch.randn(1,9,8,requires_grad=True)
        csa=torch.randn(1,1,3,8,requires_grad=True); hca=torch.randn(1,4,8,requires_grad=True)
        sinks=torch.randn(3,requires_grad=True); cm=torch.ones(1,1,1,3,dtype=torch.bool); hm=torch.ones(4,dtype=torch.bool)
        args=(q,keys,csa,hca,None,cm,hm,sinks,.35)
        expected=reference(*args); expected_grads=torch.autograd.grad(expected.square().sum(),(q,keys,csa,hca,sinks))
        compiled=compile_inference_graph(fused_attention_values,'aot_eager')
        actual=compiled(*args); grads=torch.autograd.grad(actual.square().sum(),(q,keys,csa,hca,sinks))
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        for a,b in zip(grads,expected_grads): torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)

    def test_final_norm_only_processes_output_token(self):
        # Use canonical IQSession with zero blocks to isolate final projection.
        from types import SimpleNamespace
        from torch.nn import functional as F
        model=SimpleNamespace(blocks=[],embedding=torch.randn(32,8),head=torch.randn(32,8),final_norm=torch.ones(8))
        session=IQSession(model,8,torch.device('cpu'),torch.float32,None,None,[])
        try:
            ids=[1,2,3,4]
            expected=F.linear(F.rms_norm(F.embedding(torch.tensor([ids]),model.embedding),(8,),model.final_norm,eps=1e-5)[:,-1],model.head).squeeze(0)
            with patch.object(F,'rms_norm',wraps=F.rms_norm) as norm:
                actual=session.run(ids)
            self.assertEqual(tuple(norm.call_args.args[0].shape),(1,8))
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        finally:session.close()
