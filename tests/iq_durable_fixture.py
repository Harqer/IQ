"""Synthetic reference fixture using the durable runtime's actual model definitions."""
import ast, copy, pathlib, types
import torch
from torch import nn
from torch.nn import functional as F
from iq_runtime.cache import stable_topk, fp32_einsum, fused_attention_values
tree=ast.parse((pathlib.Path(__file__).resolve().parent.parent/'iq_runtime/model.py').read_text())

class Core(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c; self.scale=c.head_dim**-.5
        self.q_a_norm=nn.Identity(); self.q_b_norm=nn.Identity(); self.kv_norm=nn.Identity(); self.compressor_kv_norm=nn.Identity(); self.index_kv_norm=nn.Identity()
        d=c.hidden_size; h=c.head_dim; j=c.index_head_dim
        for k,a,b in [('q_a_proj',d,d),('q_b_proj',d,c.num_attention_heads*h),('kv_proj',d,h),('compressor_kv_proj',d,2*h),('compressor_gate_proj',d,2*h),('index_kv_proj',d,2*j),('index_gate_proj',d,2*j),('index_q_proj',d,c.index_n_heads*j),('index_weight_proj',d,c.index_n_heads)]: setattr(self,k,nn.Linear(a,b,bias=False))
        self.compressor_position_bias=nn.Parameter(torch.randn(c.csa_compress_rate,2*h)*.1); self.index_position_bias=nn.Parameter(torch.randn(c.csa_compress_rate,2*j)*.1)
        self.sinks=nn.Parameter(torch.zeros(c.num_attention_heads)); self.rotary=types.SimpleNamespace(inv_freq=torch.tensor([.2,.03]))
        self.out=nn.Linear(c.num_attention_heads*h,d,bias=False)
    def output(self,x): return self.out(x.flatten(1))

ctx={'torch':torch,'nn':nn,'F':F,'copy':copy,'CompressedSparseContextAttention':Core,'fp32_einsum':fp32_einsum,'stable_topk':stable_topk,'fused_attention_values':fused_attention_values}
cls=next(x for x in ast.walk(tree) if isinstance(x,ast.ClassDef) and x.name=='Fused')
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),'ref','exec'),ctx)
parallel_chunk=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='parallel_chunk')
exec(compile(ast.fix_missing_locations(ast.Module(body=[parallel_chunk],type_ignores=[])),'parallel','exec'),ctx)

def mixer(topk=2):
    c=types.SimpleNamespace(hidden_size=8,head_dim=4,index_head_dim=4,num_attention_heads=2,index_n_heads=2,partial_rotary_dim=4,csa_compress_rate=4,hca_compress_rate=8,sliding_window=7,index_topk=topk,max_position_embeddings=128,normalize_query_output=True,direct_token_indexer=False,normalize_candidate_nonrotary_only=False)
    return ctx['Fused'](c).eval()
