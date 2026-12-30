"""Adversarial CPU tests for the actual IQ dense-experiment mathematics."""
import unittest

import torch
from torch import nn

from iq_model.attention.compressed import compression_project, compression_pool
from iq_model.state.ssd_decay import heavy_tail_activation, trapezoid_coefficients
from iq_runtime.cache import AttentionCache, fixed_ssd_chunk
from iq_runtime.model import parallel_chunk
from tests.iq_durable_fixture import mixer


class MathematicalContractTests(unittest.TestCase):
    @torch.inference_mode()
    def test_full_geometry_partition_cancellation(self):
        # 64 heads, rank 4, value width 64, state width 128. At token 1
        # the residual is half an FP32 ULP; the next token cancels the high
        # word. Carrying only the rounded state used to erase the readout.
        b, t, r, n, p, s = 1, 3, 4, 64, 64, 128
        q = torch.ones(b,t,r,n,s,dtype=torch.bfloat16)
        k = torch.zeros_like(q)
        k[:,0,0] = 65536
        k[:,1,0] = 2.0**-9
        k[:,2,0] = -16384
        v = torch.ones(b,t,n,p,dtype=q.dtype)
        pk = torch.zeros_like(k[:,0])
        pv = torch.zeros_like(v[:,0])
        state = torch.zeros(b,n,p,s)
        low = torch.zeros_like(state)
        decay = torch.full((b,t,n), -0.6931471805599453)
        beta = torch.zeros_like(decay)
        gamma = torch.ones_like(decay)
        w = torch.zeros(n,r,p)
        w[:,0] = 1
        # Independent scalar binary64 recurrence using the contractual
        # rounded per-token FP32 alpha, which is exactly 1/2 here.
        a = float(decay[0,0,0].exp())
        h = ((65536*a + 2.0**-9)*a - 16384)
        self.assertEqual(h, 2.0**-10)
        expected = torch.full((b,r,n,p), h*s)
        for fn in (parallel_chunk, torch.compile(parallel_chunk,backend="aot_eager",fullgraph=True,dynamic=False)):
            full, fs, fl = fixed_ssd_chunk(fn,8,q,k,v,pk,pv,state,decay,beta,gamma,w,low)
            for boundary in (1,2):
                _, hs, ls = fixed_ssd_chunk(fn,8,q[:,:boundary],k[:,:boundary],v[:,:boundary],pk,pv,state,
                                             decay[:,:boundary],beta[:,:boundary],gamma[:,:boundary],w,low)
                out, final, final_low = fixed_ssd_chunk(fn,8,q[:,boundary:],k[:,boundary:],v[:,boundary:],k[:,boundary-1].clone(),v[:,boundary-1].clone(),hs,
                                                       decay[:,boundary:],beta[:,boundary:],gamma[:,boundary:],w,ls)
                torch.testing.assert_close(out[:,-1],expected,atol=0,rtol=0)
                torch.testing.assert_close(final,fs,atol=0,rtol=0)
                torch.testing.assert_close(final_low,fl,atol=0,rtol=0)
            torch.testing.assert_close(full[:,-1],expected,atol=0,rtol=0)

    @torch.inference_mode()
    def test_non_dyadic_composite_decay_cancellation(self):
        # The tree multiplier needs a low word too: otherwise grouping
        # two ordinary FP32 alphas rounds their product before state scaling.
        q=torch.ones(1,4,4,1,1)
        k=torch.zeros_like(q)
        v=torch.ones(1,4,1,1)
        initial=torch.full((1,1,1,1),2.0**24)
        low=torch.zeros_like(initial)
        decay=torch.tensor([[[0.],[0.],[-.37],[-.91]]])
        alpha=decay.exp().double()
        exact=float(initial.item()*alpha[0,2,0]*alpha[0,3,0])
        cancelling=torch.tensor(exact,dtype=torch.float32)
        k[:,3,0]=-cancelling
        zero=torch.zeros_like(decay);gamma=torch.ones_like(decay)
        w=torch.tensor([[[1.],[0.],[0.],[0.]]])
        args=q,k,v,k[:,0].clone(),v[:,0].clone(),initial,decay,zero,gamma,w,low
        y,h,l=parallel_chunk(*args)
        expected=torch.tensor(exact-float(cancelling))
        torch.testing.assert_close(y[:,-1],expected.expand_as(y[:,-1]),atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(h+l,expected.expand_as(h),atol=2e-7,rtol=2e-6)

    @torch.inference_mode()
    def test_state_persistence_preserves_low_word(self):
        from types import SimpleNamespace
        from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State
        from iq_runtime.persistence import slots, restore_session
        cfg=CPUConfig(32,24,d_state=8,headdim=8)
        src=CPUMamba3State.create(1,cfg)
        src.ssm.fill_(32768.)
        src.ssm_low.fill_(2.0**-9)
        dest=CPUMamba3State.create(1,cfg)
        before=SimpleNamespace(states={1:src},capacity=8,pos=2,valid=True)
        after=SimpleNamespace(states={1:dest},capacity=8,pos=0,valid=True)
        tensors={k:v.clone() for k,v in slots(before)}
        data=dict(capacity=8,position=2,tensors=tensors)
        missing=dict(data,tensors={k:v for k,v in tensors.items() if not k.endswith(".ssm_low")})
        with self.assertRaisesRegex(ValueError,"cache structure mismatch"):
            restore_session(after,missing)
        restore_session(after,data)
        torch.testing.assert_close(dest.ssm,src.ssm,atol=0,rtol=0)
        torch.testing.assert_close(dest.ssm_low,src.ssm_low,atol=0,rtol=0)

    @torch.inference_mode()
    def test_mixed_previous_value_rounding_full_geometry(self):
        b,t,r,n,p,s=1,2,4,64,64,128
        q=torch.ones(b,t,r,n,s)
        k=torch.zeros_like(q);k[:,0,0]=32
        v=torch.full((b,t,n,p),1+2.0**-8)
        pk=torch.zeros_like(k[:,0]).bfloat16()
        pv=torch.zeros_like(v[:,0]).bfloat16()
        initial=torch.zeros(b,n,p,s);low=torch.zeros_like(initial)
        log_a=torch.zeros(b,t,n);beta=torch.zeros_like(log_a);beta[:,1]=1
        gamma=torch.zeros_like(beta);w=torch.zeros(n,r,p);w[:,0]=1
        full,state,_=parallel_chunk(q,k,v,pk,pv,initial,log_a,beta,gamma,w,low)
        _,h,l=parallel_chunk(q[:,:1],k[:,:1],v[:,:1],pk,pv,initial,log_a[:,:1],beta[:,:1],gamma[:,:1],w,low)
        split,final,_=parallel_chunk(q[:,1:],k[:,1:],v[:,1:],k[:,0].bfloat16(),v[:,0].bfloat16(),h,log_a[:,1:],beta[:,1:],gamma[:,1:],w,l)
        torch.testing.assert_close(state,torch.full_like(state,32),atol=0,rtol=0)
        torch.testing.assert_close(split,full[:,1:],atol=0,rtol=0)
        torch.testing.assert_close(final,state,atol=0,rtol=0)

    def test_full_geometry_gradient_across_persisted_state(self):
        from tests.test_iq_durable_decay import DecayTests
        generator=torch.Generator().manual_seed(317)
        b,t,r,n,p,s=1,2,4,64,64,128
        def sample(*shape):
            return (torch.randn(shape,generator=generator)*.125).requires_grad_()
        args=(sample(b,t,r,n,s),sample(b,t,r,n,s),sample(b,t,n,p),
              sample(b,r,n,s),sample(b,n,p),sample(b,n,p,s),
              (-torch.rand(b,t,n,generator=generator)).requires_grad_(),
              (torch.rand(b,t,n,generator=generator)*.1).requires_grad_(),
              (torch.rand(b,t,n,generator=generator)*.1).requires_grad_(),sample(n,r,p))
        q,k,v,pk,pv,initial,log_a,beta,gamma,w=args
        first,hi,lo=parallel_chunk(q[:,:1],k[:,:1],v[:,:1],pk,pv,initial,
                                    log_a[:,:1],beta[:,:1],gamma[:,:1],w,torch.zeros_like(initial))
        second,final,_=parallel_chunk(q[:,1:],k[:,1:],v[:,1:],k[:,0].clone(),v[:,0].clone(),hi,
                                       log_a[:,1:],beta[:,1:],gamma[:,1:],w,lo)
        output=torch.cat((first,second),1)
        actual=torch.autograd.grad(output.square().mean()+final.square().mean(),args)
        expected, reference=DecayTests.oracle(*args)
        oracle=torch.autograd.grad(expected.square().mean()+reference.square().mean(),args)
        torch.testing.assert_close(output,expected,atol=1e-5,rtol=2e-5)
        torch.testing.assert_close(final,reference,atol=1e-5,rtol=2e-5)
        for value,ref in zip(actual,oracle):
            torch.testing.assert_close(value,ref,atol=1e-9,rtol=2e-5)

    def test_trapezoid_tail_and_both_saturated_gradients(self):
        logits=torch.tensor([-90.,-20.,0.,20.,90.],requires_grad=True)
        dt=torch.full_like(logits,100.)
        log_a=torch.full_like(logits,-1.)
        beta,gamma=trapezoid_coefficients(log_a,dt,logits)
        slope=torch.sigmoid(logits.detach().double())*torch.sigmoid(-logits.detach().double())
        # FP64 independent formula; check each coefficient and each derivative,
        # including the derivative of the rounded-to-one probability.
        expected=(torch.sigmoid(-logits.detach().double())*dt.double()*log_a.double().exp(),
                  torch.sigmoid(logits.detach().double())*dt.double())
        for actual,ref in zip((beta,gamma),expected):
            torch.testing.assert_close(actual,ref.float(),atol=0,rtol=3e-6)
        db,=torch.autograd.grad(beta.sum(),logits,retain_graph=True)
        dg,=torch.autograd.grad(gamma.sum(),logits)
        torch.testing.assert_close(db,(-slope*dt.double()*log_a.double().exp()).float(),atol=0,rtol=3e-6)
        torch.testing.assert_close(dg,(slope*dt.double()).float(),atol=0,rtol=3e-6)
        self.assertGreater(gamma[0].item(),0)
        self.assertGreater(dg[3].item(),0)
        join=torch.tensor(0.,requires_grad=True)
        self.assertEqual(torch.autograd.grad(heavy_tail_activation(join),join)[0].item(),1.)

    def test_fp32_compressor_rounding_oracle_under_autocast(self):
        # A BF16 projection prematurely rounds 1 + 2^-8 to one, so
        # averaging the two projections loses the fractional contribution.
        projection=nn.Linear(2,1,bias=False)
        with torch.no_grad(): projection.weight.copy_(torch.tensor([[1.,2.0**-8]]))
        x=torch.tensor([[[1.,1.],[-1.,0.]]])
        gate=torch.zeros(1,2,1)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            old=(projection(x)*gate.softmax(1).bfloat16()).sum(1)
            values=compression_project(projection,x)
            actual=compression_pool(values,gate,1,torch.bfloat16)
        expected=((x.double()@projection.weight.detach().double().T)*.5).sum(1).bfloat16()
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        self.assertEqual(old.item(),0.)
        self.assertNotEqual(actual.item(),0.)

    @torch.inference_mode()
    def test_trailing_rotary_single_rounding(self):
        # Independent complex rotation, with the unchanged nonrotary prefix.
        from iq_model.attention.compressed import CompressedContextConfig
        from iq_runtime.model import AttentionMixer
        config=CompressedContextConfig(hidden_size=8,num_attention_heads=2,head_dim=8,
            q_lora_rank=8,partial_rotary_dim=4,max_position_embeddings=1024,
            sliding_window=7,o_groups=1,o_lora_rank=4,index_n_heads=2,index_head_dim=8)
        model=AttentionMixer(config,"csa").eval()
        x=torch.tensor([[[[1.,3.,5.,7.,1.5,-.75,2.25,-3.5]],
                         [[-1.,2.,4.,8.,-2.,.375,1.25,2.5]]]],dtype=torch.bfloat16)
        positions=torch.tensor([3,17])
        phase=(positions.float()[:,None]*model.core.rotary.inv_freq.float()).double()
        z=torch.view_as_complex(x[...,-4:].double().reshape(1,2,1,2,2))
        for inverse in (False,True):
            real=torch.view_as_real(z*torch.polar(torch.ones_like(phase),-phase if inverse else phase)[None,:,None]).flatten(-2)
            expected=torch.cat((x[...,:4],real.bfloat16()),-1)
            actual=model.rope(x,positions,inverse=inverse)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            torch.testing.assert_close(actual[...,:4],x[...,:4],atol=0,rtol=0)

    @torch.inference_mode()
    def test_dynamic_ring_multiwrap_and_compressed_boundary(self):
        torch.manual_seed(79)
        for mode in ("csa","hca"):
            m=mixer(2,mode)
            x=torch.randn(1,37,8)*.1
            cache=AttentionCache(m,37,torch.device("cpu"),torch.float32)
            q=torch.tensor([36]);target=torch.zeros(1,dtype=torch.long);retrieval=torch.zeros(1)
            expected,_=m(x,q,target,retrieval)
            segments=[cache.prefill(m,x[:,:17])]
            segments.extend(cache.forward(m,piece) for piece in x[:,17:].split(7,dim=1))
            torch.testing.assert_close(torch.cat(segments,1),expected,atol=2e-6,rtol=2e-5)
            pos=torch.arange(30,37)
            keys=m.rope(m.core.kv_norm(m.core.kv_proj(x[:,30:])),pos)
            torch.testing.assert_close(cache.local.index_select(1,pos%cache.window),keys,atol=2e-6,rtol=2e-5)


if __name__=="__main__":
    unittest.main()
