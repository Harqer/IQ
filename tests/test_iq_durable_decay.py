"""Independent FP64 oracle for the canonical MIMO SSD decay arithmetic."""
import unittest
import torch
from tests.iq_durable_fixture import ctx
from iq_runtime.cache import fixed_ssd_chunk


class DecayTests(unittest.TestCase):
    @torch.inference_mode()
    def test_large_decay_does_not_erase_later_intervals(self):
        q = k = torch.ones(1,3,4,1,1)
        v = torch.ones(1,3,1,1)
        old_k = torch.zeros(1,4,1,1)
        old_v = torch.zeros(1,1,1)
        initial = torch.zeros(1,1,1,1)
        log_a = torch.tensor([[[-1e8],[-1.],[-1.]]])
        beta = torch.zeros_like(log_a)
        gamma = torch.ones_like(log_a)
        mx = torch.ones(1,4,1)
        args = q,k,v,old_k,old_v,initial,log_a,beta,gamma,mx
        expected,state = self.oracle(*args)
        for fn in (ctx['parallel_chunk'],lambda *a:fixed_ssd_chunk(ctx['parallel_chunk'],8,*a)):
            actual,final = fn(*args)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(final,state,atol=1e-6,rtol=1e-6)

    @staticmethod
    def oracle(q,k,v,old_k,old_v,initial,log_a,beta,gamma,mx,initial_low=None):
        state=initial.double();
        if initial_low is not None: state=state+initial_low.double()
        pk=old_k.double();pv=old_v.double();out=[]
        weights=mx.double().permute(1,0,2)
        for i in range(q.shape[1]):
            state=state*log_a[:,i,:,None,None].double().exp()
            for rank in range(q.shape[2]):
                current=v[:,i].double()*weights[rank];previous=pv*weights[rank]
                state=state+gamma[:,i,:,None,None].double()*current.unsqueeze(-1)*k[:,i,rank].double().unsqueeze(-2)
                state=state+beta[:,i,:,None,None].double()*previous.unsqueeze(-1)*pk[:,rank].unsqueeze(-2)
            out.append((state[:,None]*q[:,i].double().unsqueeze(-2)).sum(-1))
            pk=k[:,i].to(old_k.dtype).double();pv=v[:,i].to(old_v.dtype).double()
        result=torch.stack(out,1).float(),state.float()
        if initial_low is not None: return (*result,(state-state.float().double()).float())
        return result

    @torch.inference_mode()
    def test_mixed_decay_bf16_rank4_with_nonzero_boundary(self):
        torch.manual_seed(72)
        for t in (1,7,8,32):
            b,r,n,s,p=1,4,3,8,5
            q=torch.randn(b,t,r,n,s).bfloat16();k=torch.randn_like(q);v=torch.randn(b,t,n,p).bfloat16()
            old_k=torch.randn(b,r,n,s).bfloat16();old_v=torch.randn(b,n,p).bfloat16()
            initial=torch.randn(b,n,p,s);log_a=-torch.rand(b,t,n)*2
            log_a[:,0,0]=-1e8
            dt=torch.rand(b,t,n);trap=torch.rand(b,t,n)
            beta=(1-trap)*dt*log_a.exp();gamma=trap*dt;mx=torch.rand(n,r,p).bfloat16()
            args=q,k,v,old_k,old_v,initial,log_a,beta,gamma,mx
            expected,state=self.oracle(*args)
            for fn in (ctx['parallel_chunk'],lambda *a:fixed_ssd_chunk(ctx['parallel_chunk'],32,*a)):
                actual,final=fn(*args)
                torch.testing.assert_close(actual,expected,atol=1e-5,rtol=2e-5)
                torch.testing.assert_close(final,state,atol=1e-5,rtol=2e-5)


    def test_training_gradients_against_independent_recurrence(self):
        torch.manual_seed(12)
        b,t,r,n,s,p=1,7,4,2,5,3
        args=tuple(x.requires_grad_() for x in (
            torch.randn(b,t,r,n,s)*.2,torch.randn(b,t,r,n,s)*.2,
            torch.randn(b,t,n,p)*.2,torch.randn(b,r,n,s)*.2,
            torch.randn(b,n,p)*.2,torch.randn(b,n,p,s)*.2,
            -torch.rand(b,t,n),torch.rand(b,t,n)*.1,torch.rand(b,t,n)*.1,torch.rand(n,r,p)))
        y,st=ctx['parallel_chunk'](*args)
        actual=torch.autograd.grad(y.square().sum()+st.square().sum(),args)
        y,st=self.oracle(*args)
        expected=torch.autograd.grad(y.square().sum()+st.square().sum(),args)
        for a,ref in zip(actual,expected):
            torch.testing.assert_close(a,ref,atol=1e-6,rtol=2e-5)

    @torch.inference_mode()
    def test_fullgraph_capture_with_aot_eager(self):
        torch.manual_seed(14)
        b,t,r,n,s,p=1,7,4,2,5,3
        q=torch.randn(b,t,r,n,s).bfloat16();k=torch.randn_like(q);v=torch.randn(b,t,n,p).bfloat16()
        old_k=torch.randn(b,r,n,s).bfloat16();old_v=torch.randn(b,n,p).bfloat16()
        initial=torch.randn(b,n,p,s);log_a=-torch.rand(b,t,n);log_a[:,0,0]=-1e8
        beta=torch.rand(b,t,n)*.1;gamma=torch.rand(b,t,n)*.1;mx=torch.rand(n,r,p).bfloat16()
        args=q,k,v,old_k,old_v,initial,log_a,beta,gamma,mx
        compiled=torch.compile(ctx['parallel_chunk'],backend='aot_eager',fullgraph=True,dynamic=False)
        actual,final=fixed_ssd_chunk(compiled,8,*args)
        expected,state=self.oracle(*args)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=2e-5)
        torch.testing.assert_close(final,state,atol=1e-5,rtol=2e-5)


if __name__=='__main__':unittest.main()
