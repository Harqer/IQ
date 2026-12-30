"""Exercise the actual compiled Mamba prefill boundary and SSD error controls."""
import types
import functools
import unittest
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from tests.iq_durable_fixture import ctx
from tests import test_iq_durable_decay
from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU, materialize_mimo_rank
from iq_runtime.cache import (IQSession, compile_inference_graph, dense_mamba_prefill_features, dense_mamba_prefill_projection,
                              fixed_ssd_chunk, prefill_mamba_block, residual_mlp, dense_mamba_decode_features, dense_mamba_decode_output)
from iq_runtime.model import parallel_chunk, parallel_prefill, parallel_prefill_features, mimo_rank_contract
from iq_runtime.qualification import compare_ssd_paths, verify_mamba_prefill_graph


class PrefillCompilationTests(unittest.TestCase):
    @staticmethod
    @torch.no_grad()
    def fixture(dtype):
        torch.manual_seed(42)
        cfg=CPUConfig(16,2,d_state=8,headdim=8)
        blocks=[]
        for i in (1,2):
            block=nn.Module(); block.i=i
            block.mixer=Mamba3CPU(cfg,layer_idx=i-1,dtype=dtype,device='cpu')
            block.mixer.core.in_proj.weight.normal_(std=.12)
            block.mixer.core.out_proj.weight.normal_(std=.12)
            for name,value in [('norm_weight',torch.ones(16)),('norm2_weight',torch.ones(16)),
                               ('mlp_fc1_weight',torch.randn(32,16)*.1),('mlp_fc2_weight',torch.randn(16,16)*.1)]:
                block.register_buffer(name,value.to(dtype))
            blocks.append(block)
        return types.SimpleNamespace(blocks=blocks,embedding=(torch.randn(40,16)*.1).to(dtype),
                                     head=(torch.randn(40,16)*.1).to(dtype),final_norm=torch.ones(16,dtype=dtype))

    @torch.inference_mode()
    def test_fullgraph_mixer_and_mlp_on_real_mamba_prefill(self):
        for dtype in (torch.float32,torch.bfloat16):
            torch.compiler.reset()
            model=self.fixture(dtype)
            def new(backend):
                return IQSession(model,40,torch.device('cpu'),dtype,parallel_prefill,CPUMamba3State,[],
                                 mamba_prefill_compile_backend=backend,ssd_chunk_fn=parallel_chunk,prefill_tile_tokens=8)
            for length in (6,8,17):
                with self.subTest(dtype=dtype,length=length):
                    with patch('iq_runtime.cache.compile_inference_graph',wraps=compile_inference_graph) as compile:
                        compiled=new('aot_eager')
                    self.assertEqual([c.args[0] for c in compile.call_args_list],[dense_mamba_prefill_features,dense_mamba_prefill_projection,residual_mlp])
                    eager=new(None)
                    addresses={i: tuple(getattr(st,k).data_ptr() for k in ('angle','angle_low','ssm','ssm_low','k','v')) for i,st in compiled.states.items()}
                    ids=list(range(1,length+1))
                    try:
                        expected=eager.run(ids); actual=compiled.run(ids)
                        # Small BF16 differences between distinct GEMM geometries
                        # are assessed at least as tightly as the live parity gate.
                        torch.testing.assert_close(actual,expected,atol=.005 if dtype==torch.bfloat16 else 1e-5,rtol=.01 if dtype==torch.bfloat16 else 2e-5)
                        self.assertEqual(compiled.pos,length)
                        for i in addresses:
                            for k in ('angle','angle_low','ssm','ssm_low','k','v'):
                                a,b=getattr(compiled.states[i],k),getattr(eager.states[i],k)
                                self.assertEqual(a.dtype,b.dtype)
                                torch.testing.assert_close(a,b,atol=1e-5,rtol=2e-5)
                            self.assertEqual(addresses[i],tuple(getattr(compiled.states[i],k).data_ptr() for k in ('angle','angle_low','ssm','ssm_low','k','v')))
                            self.assertEqual(compiled.states[i].ssm.dtype,torch.float32)
                            self.assertEqual(compiled.states[i].angle.dtype,torch.float32)
                        # Both sessions must consume the real final-token state.
                        torch.testing.assert_close(compiled.run([length+1]),eager.run([length+1]),
                                                   atol=.005 if dtype==torch.bfloat16 else 1e-5,
                                                   rtol=.01 if dtype==torch.bfloat16 else 2e-5)
                    finally:compiled.close();eager.close()
        torch.compiler.reset()

    @torch.inference_mode()
    def test_compiled_block_against_independent_fp64_scan_with_nonzero_boundary(self):
        torch.compiler.reset()
        dtype=torch.float32
        block=self.fixture(dtype).blocks[0]
        cfg=block.mixer.config
        torch.manual_seed(9)
        residual=torch.randn(1,13,16)*.1
        initial=CPUMamba3State.create(1,cfg,device='cpu',kv_dtype=dtype)
        for key in ('angle','angle_low','ssm','ssm_low','k','v'):
            getattr(initial,key).normal_(std=.1)
        actual_state=initial.clone_state()
        padded=functools.partial(parallel_prefill_features,chunk_fn=functools.partial(fixed_ssd_chunk,parallel_chunk,8))
        actual=prefill_mamba_block(block,residual,actual_state,padded,
                                   compile_inference_graph(dense_mamba_prefill_features,'aot_eager'),
                                   compile_inference_graph(dense_mamba_prefill_projection,'aot_eager'),
                                   compile_inference_graph(residual_mlp,'aot_eager'),8,8,dtype)
        # Independent FP64 per-token state recurrence, with the original
        # full-prefix normalization and MLP and no padded logical tokens.
        norm=F.rms_norm(residual,(16,),block.norm_weight,eps=1e-5)
        state=initial.clone_state();outputs=[]
        for piece in norm.split(8,dim=1):
            y,state=parallel_prefill(block.mixer,piece,state,8,chunk_fn=test_iq_durable_decay.DecayTests.oracle)
            outputs.append(y)
        ref_residual=residual+torch.cat(outputs,1).float()
        a,g=F.linear(F.rms_norm(ref_residual,(16,),block.norm2_weight,eps=1e-5),block.mlp_fc1_weight).chunk(2,-1)
        expected=ref_residual+F.linear(a*F.silu(g),block.mlp_fc2_weight)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=2e-5)
        for key in ('angle','angle_low','ssm','ssm_low','k','v'):
            torch.testing.assert_close(getattr(actual_state,key),getattr(state,key),atol=1e-5,rtol=2e-5)
        torch.compiler.reset()

    @torch.inference_mode()
    def test_rank_contraction_cast_boundary_with_captured_rounding_case(self):
        # Block 23 v5e rank products at token 0, head 30, feature 10.
        # BF16 product rounding changes the eventual projected BF16 value.
        gated=torch.tensor([-18.516828536987305,-13.424567222595215,
                            -20.030237197875977,-8.875711441040039]).reshape(1,1,4,1,1)
        weight=torch.tensor([.0859375,.1103515625,.01397705078125,.201171875]).reshape(4,1,1)
        expected=(gated.double()*weight.double()).sum(2).float().reshape(1,1,1)
        wrong=(gated*weight).bfloat16().float().sum(2).reshape(1,1,1)
        self.assertEqual(expected.bfloat16().item(),-5.125)
        self.assertEqual(wrong.bfloat16().item(),-5.15625)

        block=nn.Module(); block.mixer=nn.Module(); block.mixer.core=nn.Module()
        block.mixer.core.out_proj=nn.Linear(1,1,bias=False,dtype=torch.bfloat16)
        block.mixer.core.out_proj.weight.fill_(1)
        block.norm_weight=torch.ones(1,dtype=torch.bfloat16)
        residual=torch.zeros(1,1,1)
        def rank_features(mixer,x,state,chunk_size):
            return mimo_rank_contract(gated,weight).reshape_as(x),state
        tile=compile_inference_graph(dense_mamba_prefill_features,'aot_eager')
        project=compile_inference_graph(dense_mamba_prefill_projection,'aot_eager')
        features,_=tile(block,residual,None,rank_features,8,torch.bfloat16)
        self.assertEqual(features.dtype,torch.float32)
        torch.testing.assert_close(features,expected,atol=1e-6,rtol=0)
        actual=project(block,residual,features,torch.bfloat16)
        torch.testing.assert_close(actual,expected.bfloat16().float(),atol=0,rtol=0)
        self.assertFalse(torch.equal(actual,wrong.bfloat16().float()))
        torch.compiler.reset()

    @torch.inference_mode()
    def test_compiled_decode_rank_boundary_and_state(self):
        torch.compiler.reset()
        dtype=torch.bfloat16
        model=self.fixture(dtype)
        def new(backend):
            return IQSession(model,40,torch.device('cpu'),dtype,parallel_prefill,CPUMamba3State,[],
                             mamba_compile_backend=backend,ssd_chunk_fn=parallel_chunk,prefill_tile_tokens=8)
        with patch('iq_runtime.cache.compile_inference_graph',wraps=compile_inference_graph) as compile:
            compiled=new('aot_eager')
        self.assertEqual([c.args[0] for c in compile.call_args_list],
                         [dense_mamba_decode_features,dense_mamba_decode_output])
        eager=new(None)
        try:
            for seq in ([1,2,3,4,5,6],[7],[8],[9]):
                a,b=compiled.run(seq),eager.run(seq)
                torch.testing.assert_close(a,b,atol=0,rtol=0)
                for i in compiled.states:
                    for k in ('angle','angle_low','ssm','ssm_low','k','v'):
                        torch.testing.assert_close(getattr(compiled.states[i],k),getattr(eager.states[i],k),atol=0,rtol=0)
        finally:
            compiled.close();eager.close();torch.compiler.reset()

    @torch.inference_mode()
    def test_eager_tpu_rank_boundary_uses_device_synchronization(self):
        tpu=types.SimpleNamespace(device=types.SimpleNamespace(type='tpu'))
        with patch('torch.accelerator.synchronize') as sync:
            materialize_mimo_rank(tpu)
            sync.assert_called_once_with()
            materialize_mimo_rank(torch.zeros(1))
            sync.assert_called_once_with()

    def test_startup_probe_runs_the_actual_graph_before_checkpoint_recovery(self):
        from iq_runtime.config import Settings
        torch.compiler.reset()
        policy=Settings().inference_policy('tpu')
        policy.update(mamba_prefill_compile_backend='aot_eager',mamba_compile_backend='aot_eager',deferred_fusion=False)
        evidence=verify_mamba_prefill_graph(torch.device('cpu'),torch.bfloat16,policy,.05,.01)
        self.assertEqual(evidence,{'tile_tokens':8,'ssd_chunk_tokens':8,'prompt_tokens':78,'decode_tokens':1,'state':'fp32','parity':True})
        torch.compiler.reset()

    @torch.inference_mode()
    def test_ssd_math_oracle_negative_control_for_partial_tile(self):
        torch.manual_seed(7)
        fn=ctx['parallel_chunk']
        b,t,r,n,s,p=1,3,4,2,4,4
        q,k=torch.randn(b,t,r,n,s),torch.randn(b,t,r,n,s)
        v,pk,pv=torch.randn(b,t,n,p),torch.randn(b,r,n,s),torch.randn(b,n,p)
        ss=torch.randn(b,n,p,s);log_a=-torch.rand(b,t,n)
        beta,gamma=torch.rand(b,t,n)*.1,torch.rand(b,t,n)*.1
        mx=torch.randn(n,r,p)
        args=(q,k,v,pk,pv,ss,log_a,beta,gamma,mx)
        actual=fixed_ssd_chunk(fn,8,*args)
        seen={}
        def check(label,x,y):seen[label]=float((x-y).abs().max())
        compare_ssd_paths('good',actual,args,fn,8,check)
        self.assertTrue(all(x<1e-5 for x in seen.values()))
        seen.clear()
        compare_ssd_paths('bad',(actual[0]+.25,actual[1]),args,fn,8,check)
        self.assertGreater(seen['bad_compiled_vs_padded_eager_output'],.2)
        self.assertLess(seen['bad_padded_vs_unpadded_eager_output'],1e-5)
        self.assertLess(seen['bad_compiled_vs_padded_eager_state'],1e-5)

if __name__=='__main__':unittest.main()
