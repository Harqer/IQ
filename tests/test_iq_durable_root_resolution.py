import types
import unittest
from unittest.mock import patch
import torch
from iq_runtime.backend import precision_probe
from iq_runtime.config import Settings
from iq_runtime.cache import IQSession
from iq_runtime.qualification import qualify_decode_block
from tests.iq_durable_fixture import ctx, mixer
from torch import nn


class RootResolutionTests(unittest.TestCase):
    def test_precision_contract_rejects_split_policy(self):
        p=Settings().inference_policy('tpu')
        self.assertEqual((p['attention_precision'],p['prefill_tile_tokens'],p['ssd_chunk_tokens']),('HIGHEST',8,8))
        self.assertEqual((p['compile_backend'],p['mamba_compile_backend'],p['mamba_prefill_compile_backend']),('tpu',)*3)
        with self.assertRaises(ValueError): Settings(tpu_attention_precision='HIGH')

    def test_precision_probe_and_negative_controls(self):
        device=torch.device('cpu')
        self.assertTrue(precision_probe(device,backend='eager')['eager_and_compiled'])
        for index in (0,1):
            def bad(fn,**kwargs):
                def run(*args):
                    result=list(fn(*args)); result[index]=result[index]+.01; return tuple(result)
                return run
            with patch.object(torch,'compile',bad),self.assertRaises(AssertionError): precision_probe(device,backend='eager')

    @torch.inference_mode()
    def test_ssd_against_independent_fp64_recurrence(self):
        torch.manual_seed(91)
        for length in (1,6,7,8,17):
            b,t,r,n,s,p=1,length,4,3,8,5
            q=torch.randn(b,t,r,n,s)*.1; k=torch.randn_like(q); v=torch.randn(b,t,n,p)*.1
            old_k=torch.randn(b,r,n,s)*.1;old_v=torch.randn(b,n,p)*.1; initial=torch.randn(b,n,p,s)*.1
            log_a=-torch.rand(b,t,n);dt=torch.rand(b,t,n);trap=torch.rand(b,t,n)
            beta=(1-trap)*dt*log_a.exp();gamma=trap*dt;mx=torch.rand(n,r,p)
            actual,final=ctx['parallel_chunk'](q,k,v,old_k,old_v,initial,log_a,beta,gamma,mx)
            state=initial.double();pk=old_k.double();pv=old_v.double();outputs=[];weights=mx.double().permute(1,0,2)
            for i in range(t):
                state=state*log_a[:,i,:,None,None].double().exp()
                for rank in range(r):
                    current=v[:,i].double()*weights[rank];previous=pv*weights[rank]
                    state=state+gamma[:,i,:,None,None].double()*current.unsqueeze(-1)*k[:,i,rank].double().unsqueeze(-2)
                    state=state+beta[:,i,:,None,None].double()*previous.unsqueeze(-1)*pk[:,rank].unsqueeze(-2)
                outputs.append((state[:,None]*q[:,i].double().unsqueeze(-2)).sum(-1))
                pk=k[:,i].double();pv=v[:,i].double()
            torch.testing.assert_close(actual,torch.stack(outputs,1).float(),atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(final,state.float(),atol=2e-6,rtol=2e-5)

    @torch.inference_mode()
    def test_attention_block_comparison_uses_independent_states_and_detects_fault(self):
        torch.manual_seed(4)
        att=nn.Module();att.i=4;att.mixer=mixer(2)
        for name,value in [('norm_weight',torch.ones(8)),('norm2_weight',torch.ones(8)),('mlp_fc1_weight',torch.randn(16,8)*.1),('mlp_fc2_weight',torch.randn(8,8)*.1)]:att.register_buffer(name,value)
        m=types.SimpleNamespace(blocks=[att],embedding=torch.randn(32,8)*.1,head=torch.randn(32,8)*.1,final_norm=torch.ones(8))
        s=IQSession(m,32,torch.device('cpu'),torch.float32,None,None,[4],static_decode=True,compile_backend='eager')
        try:
            s.run([1,2,3,4,5,6,7]); state=s.states[4]; before=state.local.clone();x=torch.randn(1,1,8)*.1
            def check(label,a,b): torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5,msg=label)
            qualify_decode_block(s,att,x,check)
            self.assertEqual(state.pos,7);self.assertTrue(torch.equal(state.local,before))
            original=s.attention_decode
            def wrong(*a):return original(*a)+.1
            s.attention_decode=wrong
            with self.assertRaises(AssertionError):qualify_decode_block(s,att,x,check)
            self.assertEqual(state.pos,7);self.assertTrue(torch.equal(state.local,before))
        finally:s.close()

if __name__=='__main__': unittest.main()
