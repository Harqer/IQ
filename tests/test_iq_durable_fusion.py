"""Explicit mode selection and same-input isolation; no accelerator allocation."""
import contextlib
import types
import unittest
from unittest.mock import Mock, patch
import torch
from torch import nn
from torch.nn import functional as F
from iq_runtime.backend import eager_scope
from iq_runtime.cache import dense_mamba_prefill_features, dense_mamba_prefill_projection, residual_mlp
from iq_runtime.qualification import compare_mamba_prefill_modes
from iq_model.state.mamba3_cpu import CPUMamba3State


class FusionTests(unittest.TestCase):
    def test_false_policy_actually_selects_strict_eager(self):
        modes=types.SimpleNamespace(DEFER_AND_FUSE=object(),DEFER_NEVER=object())
        tpu=types.SimpleNamespace(EagerMode=modes,set_eager_mode=Mock(return_value=contextlib.nullcontext()))
        with patch.object(torch,'tpu',tpu,create=True):
            with eager_scope(types.SimpleNamespace(type='tpu'),False): pass
            tpu.set_eager_mode.assert_called_once_with(modes.DEFER_NEVER)
            with eager_scope(types.SimpleNamespace(type='tpu'),True): pass
            tpu.set_eager_mode.assert_called_with(modes.DEFER_AND_FUSE)
            with eager_scope(torch.device('cpu'),False): pass
            self.assertEqual(tpu.set_eager_mode.call_count,2)

    @torch.inference_mode()
    def test_mode_probe_separates_fusion_from_same_geometry_eager(self):
        torch.manual_seed(16)
        mode=[False]
        @contextlib.contextmanager
        def scope(device,deferred):
            previous=mode[0];mode[0]=deferred
            try:yield
            finally:mode[0]=previous
        class Block(nn.Module):
            def __init__(self):
                super().__init__();self.i=19
                self.mixer=nn.Module(); self.mixer.config=types.SimpleNamespace(nheads=2,headdim=4,d_state=4,mimo_rank=4,num_rope_angles=1)
                self.mixer.core=nn.Module();self.mixer.core.in_proj=nn.Linear(8,8,bias=False);self.mixer.core.out_proj=nn.Linear(8,8,bias=False)
                self.norm_weight=torch.ones(8);self.norm2_weight=torch.ones(8)
                self.mlp_fc1_weight=torch.randn(16,8)*.1;self.mlp_fc2_weight=torch.randn(8,8)*.1
            def forward(self,residual,*_):
                norm=F.rms_norm(residual,(8,),self.norm_weight,eps=1e-5)
                y=self.mixer.core.out_proj(self.mixer.core.in_proj(norm))
                return residual_mlp(self,residual+y,torch.float32),None
        block=Block();residual=torch.randn(1,7,8);original=residual.clone()
        def prefill(mixer,x,state,chunk_size):
            y=mixer.core.in_proj(x)
            return y,state
        def compiled(mixer,x,state,chunk_size):
            # Simulate a backend-specific discrepancy at the input to out_proj.
            h=mixer.core.in_proj(x)
            if mode[0]:h=h+.25
            return h,state
        def compiled_tile(block,residual,state,prefill,chunk_tokens,dtype):
            return dense_mamba_prefill_features(block,residual,state,compiled,chunk_tokens,dtype)
        session=types.SimpleNamespace(device=torch.device('cpu'),dtype=torch.float32,state_type=CPUMamba3State,
            mamba_prefill_features=prefill,mamba_prefill_tile=compiled_tile,mamba_prefill_projection=dense_mamba_prefill_projection,mamba_prefill_mlp=residual_mlp,
            prefill_tile_tokens=8,ssd_chunk_tokens=8,deferred_fusion=True)
        norm=F.rms_norm(residual,(8,),block.norm_weight,eps=1e-5)
        with scope(session.device,True):
            y,_=compiled(block.mixer,norm,None,8)
            observed=residual_mlp(block,residual+block.mixer.core.out_proj(y),torch.float32)
        errors={}
        def check(label,a,b):errors[label]=float((a-b).abs().max())
        with patch('iq_runtime.qualification.eager_scope',scope):
            compare_mamba_prefill_modes(session,block,residual,observed,None,None,None,check)
        prefix='prefill_modes_block_19_'
        self.assertGreater(errors[prefix+'fused_compiled_vs_reference'],0)
        self.assertEqual(errors[prefix+'strict_compiled_vs_reference'],0)
        self.assertEqual(errors[prefix+'fused_eager_cache_vs_reference'],0)
        self.assertEqual(errors[prefix+'isolated_vs_observed'],0)
        self.assertGreater(errors[prefix+'fused_compiled_vs_eager_cache'],0)
        self.assertFalse(any('instrumented' in key for key in errors))
        torch.testing.assert_close(residual,original,atol=0,rtol=0)
        self.assertFalse(mode[0])
        self.assertFalse(block.mixer.core.in_proj._forward_hooks)
        self.assertFalse(block.mixer.core.out_proj._forward_hooks)


if __name__=='__main__':unittest.main()
