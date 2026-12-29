"""Structural reuse, independent numerical and policy checks (not accelerator benchmarks)."""
import unittest
from unittest.mock import patch
import torch
from tests.iq_durable_fixture import ctx
from iq_runtime.backend import compile_inference_graph, precision_probe
from iq_runtime.cache import fused_attention_values
from iq_runtime.config import Settings
from tests import test_iq_durable_decay as decay


class MemoryReuseTests(unittest.TestCase):
    def test_rank_contractions_and_state_first_precision(self):
        torch.manual_seed(729)
        b,t,r,n,s,p=1,8,4,3,8,5
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            q=torch.randn(b,t,r,n,s).to(dtype)
            k=torch.randn_like(q); v=torch.randn(b,t,n,p).to(dtype)
            old_k=torch.randn(b,r,n,s).to(dtype); old_v=torch.randn(b,n,p).to(dtype)
            initial=torch.randn(b,n,p,s); log_a=-torch.rand(b,t,n)
            beta=torch.rand(b,t,n)*.1; gamma=torch.rand(b,t,n)*.1
            weight=torch.rand(n,r,p).to(dtype)
            args=q,k,v,old_k,old_v,initial,log_a,beta,gamma,weight
            with patch.object(torch,'matmul',wraps=torch.matmul) as matmul:
                out,state=ctx['parallel_chunk'](*args)
            # Two batched rank outer products and one state-first readout;
            # affine prefix stages do not repeat rank contractions.
            self.assertEqual(matmul.call_count,3)
            self.assertEqual(tuple(matmul.call_args_list[0].args[1].shape),(b,n,t,r,s))
            self.assertEqual(tuple(matmul.call_args_list[2].args[1].shape),(b,n,t,s,p))
            expected,expected_state=decay.DecayTests.oracle(*args)
            torch.testing.assert_close(out,expected,atol=1e-5,rtol=2e-5)
            torch.testing.assert_close(state,expected_state,atol=1e-5,rtol=2e-5)
            # Different storage precision must not share a rounded current key bank.
            if dtype!=torch.float32:
                args=q,k,v,old_k.float(),old_v,initial,log_a,beta,gamma,weight
                with patch.object(torch,'matmul',wraps=torch.matmul) as matmul:
                    out,state=ctx['parallel_chunk'](*args)
                self.assertEqual(matmul.call_count,3)
                expected,expected_state=decay.DecayTests.oracle(*args)
                torch.testing.assert_close(out,expected,atol=1e-5,rtol=2e-5)
                torch.testing.assert_close(state,expected_state,atol=1e-5,rtol=2e-5)

    def test_attention_masks_rounding_and_fullgraph(self):
        torch.manual_seed(38)
        compiled=compile_inference_graph(fused_attention_values,'aot_eager')
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            for remote in (0,3):
                q=torch.randn(1,2,4,8).to(dtype); local=torch.randn(1,5,8).to(dtype)
                csa=torch.randn(1,2,remote,8).to(dtype); hca=torch.randn(1,remote,8).to(dtype)
                lm=torch.rand(1,2,1,5)>.5; cm=torch.rand(1,2,1,remote)>.5
                hm=torch.zeros(1,2,1,remote,dtype=torch.bool); sinks=torch.randn(4)
                scale=.3
                # Separate conversions and contractions, as in the pre-optimization implementation.
                sl=(torch.einsum('bqhd,bkd->bqhk',q.float(),local.float())*scale).masked_fill(~lm,-torch.inf)
                sc=(torch.einsum('bqhd,bqkd->bqhk',q.float(),csa.float())*scale).masked_fill(~cm,-torch.inf)
                sh=(torch.einsum('bqhd,bkd->bqhk',q.float(),hca.float())*scale).masked_fill(~hm,-torch.inf)
                w=torch.cat((sl,sc,sh,sinks[None,None,:,None].expand(1,2,-1,1)),-1).softmax(-1).to(dtype)
                wl,wc,wh,_=w.split((5,remote,remote,1),-1)
                expected=(torch.einsum('bqhk,bkd->bqhd',wl.float(),local.float())+torch.einsum('bqhk,bqkd->bqhd',wc.float(),csa.float())+torch.einsum('bqhk,bkd->bqhd',wh.float(),hca.float())).to(dtype)
                args=q,local,csa,hca,lm,cm,hm,sinks,scale
                for fn in (fused_attention_values,compiled):
                    torch.testing.assert_close(fn(*args),expected,atol=0,rtol=0)

    def test_backend_policy_and_compiler_options(self):
        keys=('compile_backend','mamba_compile_backend','mamba_prefill_compile_backend')
        for target,native in (('tpu','tpu'),('cuda',None),('cpu_int8',None)):
            self.assertEqual(tuple(Settings().inference_policy(target)[key] for key in keys),(native,)*3)
            settings=Settings(compile_attention=False,compile_mamba_decode=False,compile_ssd=False)
            self.assertEqual(tuple(settings.inference_policy(target)[key] for key in keys),(None,)*3)
        fn=lambda x:x
        with patch.object(torch,'compile') as compile:
            compile_inference_graph(fn,'tpu')
            compile.assert_called_once_with(fn,backend='tpu',fullgraph=True,dynamic=False)
        self.assertTrue(precision_probe(torch.device('cpu'),backend='eager',compute_dtype=torch.float16)['eager_and_compiled'])
        with patch.object(torch,'compile',side_effect=AssertionError('unexpected GPU compiler')):
            verified=precision_probe(torch.device('cpu'),backend=None,compute_dtype=torch.float16)
        self.assertTrue(verified['eager_verified']); self.assertFalse(verified['eager_and_compiled'])
