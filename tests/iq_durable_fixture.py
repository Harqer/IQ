"""Synthetic reference fixture using the durable runtime's actual model definitions."""
import ast, copy, pathlib, types
import torch
from torch import nn
from torch.nn import functional as F
from iq_runtime.cache import stable_topk, fp32_einsum, fused_attention_values
tree=ast.parse((pathlib.Path(__file__).resolve().parent.parent/'iq_runtime/model.py').read_text())

from iq_model.attention.compressed import CompressedContextConfig
from iq_runtime.model import AttentionMixer

ctx={'torch':torch,'nn':nn,'F':F}
parallel_chunk=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='parallel_chunk')
exec(compile(ast.fix_missing_locations(ast.Module(body=[parallel_chunk],type_ignores=[])),'parallel','exec'),ctx)

def mixer(topk=2,mode='csa'):
    c=CompressedContextConfig(hidden_size=8,num_attention_heads=2,head_dim=4,q_lora_rank=8,partial_rotary_dim=4,max_position_embeddings=1024,sliding_window=7,csa_compress_rate=4,hca_compress_rate=8,o_groups=1,o_lora_rank=4,index_n_heads=2,index_head_dim=4,index_topk=topk)
    return AttentionMixer(c,mode).eval()
