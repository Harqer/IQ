"""CPU equation parity, cache boundaries and architecture tests (not TPU benchmarks)."""
import importlib.util
from pathlib import Path
import sys
import unittest
import torch
from iq_model.attention.compressed import (CompressedContextConfig,
    CompressedSparseContextAttention,HeavilyCompressedContextAttention)
from iq_model.mamba_hybrid_runtime import (MIMOMixer,CompressedMixer,MambaHybridLM,
    MIXER_LAYOUT,ATTENTION_LAYERS)

p=Path(__file__).resolve().parents[1]/"experiments/mamba3-csa-hca/iq_mamba3_csa_hca_phase5e/iq_hybrid_cpu.py"
spec=importlib.util.spec_from_file_location("runtime_test_reference",p)
ref=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=ref
spec.loader.exec_module(ref)

def config():
    return CompressedContextConfig(hidden_size=16,num_attention_heads=4,head_dim=8,
        q_lora_rank=8,partial_rotary_dim=4,max_position_embeddings=32,sliding_window=5,
        csa_compress_rate=2,hca_compress_rate=4,o_groups=2,o_lora_rank=4,
        index_n_heads=2,index_head_dim=4,index_topk=3,direct_token_indexer=False)

def attention(kind):
    return (CompressedSparseContextAttention if kind=="csa" else HeavilyCompressedContextAttention)(config()).eval()

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_mimo_chunk_and_decode_parity(self):
        core=ref.Mamba3MIMOCPU(16,d_state=8,expand=2,headdim=8,mimo_rank=2).eval()
        mix=MIMOMixer(core,chunk_size=4)
        x=torch.randn(1,19,16)
        expected=core(x)
        full,_=mix.prefill(x)
        torch.testing.assert_close(full,expected,atol=4e-5,rtol=4e-5)
        pre,cache=mix.prefill(x[:,:5])
        parts=[pre]
        for i in range(5,x.shape[1]):
            y,cache=mix.decode(x[:,i:i+1],cache)
            parts.append(y)
        torch.testing.assert_close(torch.cat(parts,1),expected,atol=4e-5,rtol=4e-5)

    @torch.no_grad()
    def test_compressed_prefill_and_decode_parity(self):
        for kind in ("csa","hca"):
            core=attention(kind)
            x=torch.randn(1,19,16)
            expected=core(x)
            mixer=CompressedMixer(core,32)
            full,_=mixer.prefill(x)
            torch.testing.assert_close(full,expected,atol=5e-5,rtol=5e-5)
            for prefix in (1,3,9):
                y,cache=mixer.prefill(x[:,:prefix])
                parts=[y]
                for i in range(prefix,x.shape[1]):
                    y,cache=mixer.decode(x[:,i:i+1],cache)
                    parts.append(y)
                torch.testing.assert_close(torch.cat(parts,1),expected,atol=5e-5,rtol=5e-5)

    @torch.no_grad()
    def test_static_architecture_and_cached_logits(self):
        cfg=dict(d_model=16,d_intermediate=32,n_layer=24,vocab_size=64,
                 tie_embeddings=True,ssm_cfg=dict(d_state=8,expand=2,
                 headdim=8,ngroups=1,rope_fraction=.5,mimo_rank=2))
        foundation=ref.MambaLMCPU(cfg).eval()
        overlay={i:attention(k) for i,k in ATTENTION_LAYERS.items()}
        with self.assertRaises(ValueError):
            MambaHybridLM(foundation,{},32)
        model=MambaHybridLM(foundation,overlay,32).eval()
        self.assertEqual(tuple("mimo" if isinstance(b.mixer,MIMOMixer) else b.mixer.mode
                              for b in model.layers),MIXER_LAYOUT)
        self.assertIs(model.embedding.weight,model.lm_head.weight)
        for i,layer in enumerate(model.layers):
            self.assertIs(layer.mlp,foundation.backbone.layers[i].mlp)
        ids=torch.randint(0,64,(1,13))
        expected=model(ids)
        y,cache=model.prefill(ids[:,:3])
        torch.testing.assert_close(y,expected[:,2:3],atol=3e-4,rtol=3e-4)
        for i in range(3,13):
            y,cache=model.decode(ids[:,i:i+1],cache)
            torch.testing.assert_close(y,expected[:,i:i+1],atol=3e-4,rtol=3e-4)

if __name__=="__main__":
    unittest.main()
