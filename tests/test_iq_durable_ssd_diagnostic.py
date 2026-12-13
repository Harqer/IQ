"""Verify the actual session observer and isolate injected compiler-only errors."""
import types
import unittest
import torch
from torch import nn
from iq_durable_fixture import ctx
from iq_runtime.cache import IQSession
from iq_runtime.qualification import compare_ssd_paths

class State:
    @classmethod
    def create(cls,batch,config,device,kv_dtype):
        st=cls(); b=batch; n=config.nheads; p=config.headdim; s=config.d_state; r=config.mimo_rank
        st.angle=torch.zeros(b,n,config.num_rope_angles,device=device)
        st.ssm=torch.zeros(b,n,p,s,device=device)
        st.k=torch.zeros(b,r,n,s,device=device,dtype=kv_dtype)
        st.v=torch.zeros(b,n,p,device=device,dtype=kv_dtype)
        return st

class Core:
    def step(self,*args): raise AssertionError('unexpected decode')


def prefill(mixer,x,state,chunk_size,*,chunk_fn):
    b,t,d=x.shape; v=x.reshape(b,t,2,4); q=v.unsqueeze(2).expand(b,t,4,2,4)
    a=x.new_full((b,t,2),-.1); gamma=torch.full_like(a,.2); beta=torch.full_like(a,.1)
    args=(q,q,v,state.k,state.v,state.ssm,a,beta,gamma,x.new_ones(2,4,4))
    out,ssm=chunk_fn(*args)
    result=State(); result.angle=state.angle.clone(); result.ssm=ssm; result.k=q[:,-1].contiguous(); result.v=v[:,-1].contiguous()
    return out.sum(2).reshape(b,t,d).to(x.dtype),result

class SSDDiagnosticTests(unittest.TestCase):
    @torch.inference_mode()
    def test_session_uses_real_production_chunk_observer_and_preserves_result(self):
        torch.manual_seed(42)
        c=types.SimpleNamespace(nheads=2,headdim=4,d_state=4,mimo_rank=4,num_rope_angles=1)
        block=nn.Module();block.i=1;block.mixer=types.SimpleNamespace(config=c,core=Core())
        for name,value in [('norm_weight',torch.ones(8)),('norm2_weight',torch.ones(8)),('mlp_fc1_weight',torch.randn(16,8)*.1),('mlp_fc2_weight',torch.randn(8,8)*.1)]:
            block.register_buffer(name,value)
        model=types.SimpleNamespace(blocks=[block],embedding=torch.randn(32,8)*.1,head=torch.randn(32,8)*.1,final_norm=torch.ones(8))
        fn=ctx['parallel_chunk']
        def new():return IQSession(model,32,torch.device('cpu'),torch.float32,prefill,State,[],ssd_compile_backend='aot_eager',ssd_chunk_fn=fn,prefill_tile_tokens=8)
        a,b=new(),new();seen=[];observed=[]
        def check(label,x,y):seen.append((label,float((x-y).abs().max())))
        def observer(layer,index,args,actual):
            observed.append((layer,index,args,actual))
            compare_ssd_paths('test',actual,args,fn,8,check)
        try:
            ids=list(range(1,12));expected=a.run(ids);actual=b.run(ids,ssd_observer=observer)
            torch.testing.assert_close(expected,actual,atol=0,rtol=0)
            self.assertEqual([(l,i) for l,i,_,_ in observed],[(1,0),(1,1)])
            self.assertEqual(len(seen),8);self.assertTrue(all(x[1]<1e-5 for x in seen))
            torch.testing.assert_close(a.states[1].ssm,b.states[1].ssm,atol=0,rtol=0)
            with self.assertRaisesRegex(ValueError,'fresh dense session'):b.run([12],ssd_observer=observer)
            _,_,args,actual=observed[-1];seen.clear()
            compare_ssd_paths('bad',(actual[0]+.25,actual[1]),args,fn,8,check)
            errors=dict(seen)
            self.assertGreater(errors['bad_compiled_vs_padded_eager_output'],.2)
            self.assertLess(errors['bad_padded_vs_unpadded_eager_output'],1e-5)
            self.assertLess(errors['bad_compiled_vs_padded_eager_state'],1e-5)
        finally:a.close();b.close()

if __name__=='__main__':unittest.main()
