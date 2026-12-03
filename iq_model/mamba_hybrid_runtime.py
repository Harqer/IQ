"""Static 24-block Mamba-3/CSA/HCA architecture for single-sequence generation.

The reference MIMO checkpoint layout and recurrence are preserved. Prefill uses
bounded chunks of the affine recurrence; decode carries state instead of
replaying the prefix. Compressed attention uses the existing learned projections,
overlapping CSA compressor, HCA compressor, indexer and grouped output.
Device-independent implementation: no fallback or backend-selection policy here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .position import InterleavedRotaryEmbedding

MIXER_LAYOUT = ("mimo", "mimo", "mimo", "csa",
                "mimo", "mimo", "mimo", "hca") * 3
ATTENTION_LAYERS = {i: kind for i, kind in enumerate(MIXER_LAYOUT, 1)
                    if kind != "mimo"}


@dataclass
class MIMOState:
    recurrent: Tensor
    key: Tensor
    value: Tensor
    angle: Tensor


class MIMOMixer(nn.Module):
    """Chunked prefill and constant-state decode of the existing MIMO equations."""
    def __init__(self, core: nn.Module, chunk_size: int = 8):
        super().__init__()
        self.core = core
        self.chunk_size = chunk_size

    def initial_state(self, x: Tensor) -> MIMOState:
        c = self.core
        b = x.shape[0]
        h, r, p, n = c.nheads, c.mimo_rank, c.headdim, c.d_state
        return MIMOState(x.new_zeros(b, h, p, n), x.new_zeros(b, h, r, n),
                         x.new_zeros(b, h, r, p),
                         x.new_zeros(b, h, c.num_rope_angles))

    @staticmethod
    def rotate(x: Tensor, angle: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        cos = F.pad(angle.cos(), (0, half-angle.shape[-1]), value=1).unsqueeze(-2)
        sin = F.pad(angle.sin(), (0, half-angle.shape[-1]), value=0).unsqueeze(-2)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a*cos-b*sin, a*sin+b*cos), dim=-1)

    def chunk(self, u: Tensor, cache: MIMOState) -> tuple[Tensor, MIMOState]:
        c = self.core
        b, t, _ = u.shape
        h, r, p, n = c.nheads, c.mimo_rank, c.headdim, c.d_state
        z, x, kb, qc, dt_raw, a_raw, trap_raw, raw_angles = c.in_proj(u).split(
            (c.d_inner, c.d_inner, n*c.num_bc_heads*r, n*c.num_bc_heads*r,
             h, h, h, c.num_rope_angles), dim=-1)
        z, x = z.reshape(b,t,h,p), x.reshape(b,t,h,p)
        k = c.B_norm(kb.reshape(b,t,r,c.num_bc_heads,n))[:,:,:,0,:]
        q = c.C_norm(qc.reshape(b,t,r,c.num_bc_heads,n))[:,:,:,0,:]
        dt = F.softplus(dt_raw+c.dt_bias)
        a = -(a_raw.clamp_min(0) + 1/(1-a_raw.clamp_max(0))).clamp_min(1e-4)
        log_alpha = a*dt
        alpha = log_alpha.exp()
        trap = trap_raw.sigmoid()
        angle = (raw_angles.tanh().unsqueeze(2)*dt.unsqueeze(-1)*math.pi).cumsum(1)
        angle = angle + cache.angle.unsqueeze(1)
        k = self.rotate(k.unsqueeze(2)+c.B_bias, angle)
        q = self.rotate(q.unsqueeze(2)+c.C_bias, angle)
        v = x.unsqueeze(-2)*c.mimo_x
        gate = z.unsqueeze(-2)*c.mimo_z
        old_k = torch.cat((cache.key.unsqueeze(1),k[:,:-1]),dim=1)
        old_v = torch.cat((cache.value.unsqueeze(1),v[:,:-1]),dim=1)
        beta = ((1-trap)*dt*alpha)[...,None,None]
        gamma = (trap*dt)[...,None,None]
        update = beta*torch.einsum("bthrn,bthrp->bthpn",old_k,old_v)
        update = update + gamma*torch.einsum("bthrn,bthrp->bthpn",k,v)
        if t == 1:
            states = alpha[...,None,None]*cache.recurrent.unsqueeze(1)+update
        else:
            # S_i = exp(sum_{j<=i} log alpha_j) S_previous
            #       + sum_{j<=i} exp(sum_{j<k<=i} log alpha_k) U_j.
            # Compute bounded causal blocks; never divide by underflowed alpha.
            prefix = log_alpha.cumsum(1).transpose(1,2)
            mask = torch.ones(t,t,device=u.device,dtype=torch.bool).tril()
            decay = (prefix.unsqueeze(-1)-prefix.unsqueeze(-2)).masked_fill(
                ~mask,float("-inf")).exp()
            flat = update.transpose(1,2).reshape(b,h,t,p*n)
            inherited = prefix.exp().unsqueeze(-1)*cache.recurrent.reshape(b,h,1,p*n)
            states = (decay@flat+inherited).reshape(b,h,t,p,n).transpose(1,2)
        y = torch.einsum("bthpn,bthrn->bthrp",states,q)
        y = (y+c.D[None,None,:,None,None]*v)*F.silu(gate)
        y = (y*c.mimo_o).sum(dim=-2).reshape(b,t,c.d_inner)
        next_state = MIMOState(states[:,-1].clone(),k[:,-1].clone(),
                               v[:,-1].clone(),angle[:,-1].clone())
        return c.out_proj(y), next_state

    def prefill(self, x: Tensor) -> tuple[Tensor,MIMOState]:
        state = self.initial_state(x)
        outputs = []
        for start in range(0,x.shape[1],self.chunk_size):
            y,state = self.chunk(x[:,start:start+self.chunk_size],state)
            outputs.append(y)
        return torch.cat(outputs,dim=1),state

    def decode(self, x: Tensor, state: MIMOState) -> tuple[Tensor,MIMOState]:
        return self.chunk(x,state)


class DeviceRotary(InterleavedRotaryEmbedding):
    """Position bounds checked at model entry, not via device scalar reads."""
    def cos_sin(self, position_ids, *, dtype, device):
        freqs = position_ids.to(device=device,dtype=torch.float32).unsqueeze(-1)*self.inv_freq
        angles = freqs.repeat_interleave(2,dim=-1)
        return angles.cos().to(dtype),angles.sin().to(dtype)


@dataclass
class AttentionState:
    length: int
    hidden: Tensor
    local: Tensor
    compressed: Tensor
    index: Tensor


class CompressedMixer(nn.Module):
    """Cached CSA/HCA for one unpadded sequence and bounded context.

    The reference projections, RoPE, candidate semantics, sink and compressor
    weights are reused. The prefill is vectorized; cache rows are updated only
    once per token or compression boundary. Invalid entries stay masked.
    """
    def __init__(self, core: nn.Module, max_context: int):
        super().__init__()
        self.core = core
        self.max_context = max_context
        self.mode = core.mode
        if core.config.direct_token_indexer:
            raise ValueError("IQ uses compressed CSA index keys")
        if max_context > core.config.max_position_embeddings:
            raise ValueError("Cache exceeds RoPE capacity")
        if max_context < core.compress_rate:
            raise ValueError("Cache cannot hold one compressed group")
        core.rotary = DeviceRotary(core.config.partial_rotary_dim,
                                   core.config.max_position_embeddings,
                                   core.config.compress_rope_theta)
        self.register_buffer("positions",torch.arange(max_context),persistent=False)

    def project(self, hidden, pos):
        c = self.core
        qr = c.q_a_norm(c.q_a_proj(hidden))
        q = c.q_b_proj(qr).view(hidden.shape[0],c.config.num_attention_heads,c.config.head_dim)
        if c.config.normalize_query_output:
            q = c.q_b_norm(q)
        q = c._rope(q,pos)
        kv = c._normalize_main_candidate(c.kv_proj(hidden),c.kv_norm)
        kv = c._rope(kv.unsqueeze(1),pos).squeeze(1)
        return qr,q,kv

    def attend(self, hidden, qr, q, pos, local, local_pos, compressed, index):
        c = self.core
        local_valid = ((local_pos[None,:] <= pos[:,None]) &
                       (local_pos[None,:]+c.config.sliding_window > pos[:,None]))
        local_scores = (torch.einsum("thd,kd->thk",q.float(),local.float())*c.scale)
        local_scores = local_scores.masked_fill(~local_valid[:,None,:],float("-inf"))
        scores = [local_scores]
        picked = None
        if compressed.shape[0]:
            if self.mode == "csa":
                selected = c._streaming_index_selection(hidden,qr,pos,pos,index)
                picked = compressed.index_select(0,selected.clamp_min(0).reshape(-1))
                picked = picked.reshape(hidden.shape[0],selected.shape[1],c.config.head_dim)
                remote_scores = torch.einsum("thd,tkd->thk",q.float(),picked.float())*c.scale
                valid = selected >= 0
            else:
                remote_scores = torch.einsum("thd,kd->thk",q.float(),compressed.float())*c.scale
                valid = torch.arange(compressed.shape[0],device=q.device)[None,:] < (
                    (pos[:,None]+1)//c.compress_rate)
            scores.append(remote_scores.masked_fill(~valid[:,None,:],float("-inf")))
        scores.append(c.sinks.float().view(1,-1,1).expand(hidden.shape[0],-1,1))
        weights = torch.cat(scores,dim=-1).softmax(-1)
        nlocal = local.shape[0]
        y = torch.einsum("thk,kd->thd",weights[...,:nlocal].to(local.dtype),local)
        if compressed.shape[0]:
            remote_weights = weights[...,nlocal:-1].to(compressed.dtype)
            if picked is None:
                y = y + torch.einsum("thk,kd->thd",remote_weights,compressed)
            else:
                y = y + torch.einsum("thk,tkd->thd",remote_weights,picked)
        return c.output(c._rope(y,pos,inverse=True))

    @staticmethod
    def reserve(x: Tensor, rows: int) -> Tensor:
        return F.pad(x,(0,0,0,rows-x.shape[0]))

    def prefill(self,x: Tensor) -> tuple[Tensor,AttentionState]:
        c = self.core
        hidden = x[0]
        n = hidden.shape[0]
        pos = self.positions[:n]
        qr,q,local = self.project(hidden,pos)
        compressed = c._compress_main(hidden,pos)
        index = c._index_keys(hidden,pos) if self.mode=="csa" else hidden.new_empty((0,c.config.index_head_dim))
        y = self.attend(hidden,qr,q,pos,local,pos,compressed,index)
        count = self.max_context//c.compress_rate
        cache = AttentionState(n,self.reserve(hidden,self.max_context),
                               self.reserve(local,self.max_context),
                               self.reserve(compressed,count),
                               self.reserve(index,count) if self.mode=="csa" else index)
        return y.unsqueeze(0),cache

    def decode(self,x: Tensor,cache: AttentionState) -> tuple[Tensor,AttentionState]:
        c = self.core
        n = cache.length
        hidden = x[0]
        pos = self.positions[n:n+1]
        qr,q,local = self.project(hidden,pos)
        cache.hidden.index_copy_(0,pos,hidden)
        cache.local.index_copy_(0,pos,local)
        if (n+1)%c.compress_rate == 0:
            # CSA overlaps the previous group. HCA compresses a disjoint group.
            groups = 2 if self.mode=="csa" else 1
            start = max(0,n+1-groups*c.compress_rate)
            tail,tail_pos = cache.hidden[start:n+1],self.positions[start:n+1]
            slot = self.positions[(n+1)//c.compress_rate-1:(n+1)//c.compress_rate]
            cache.compressed.index_copy_(0,slot,c._compress_main(tail,tail_pos)[-1:])
            if self.mode=="csa":
                cache.index.index_copy_(0,slot,c._index_keys(tail,tail_pos)[-1:])
        y = self.attend(hidden,qr,q,pos,cache.local,self.positions,cache.compressed,cache.index)
        cache.length = n+1
        return y.unsqueeze(0),cache


class HybridBlock(nn.Module):
    def __init__(self, original, mixer):
        super().__init__()
        self.norm = original.norm
        self.mixer = mixer
        self.norm2 = original.norm2
        self.mlp = original.mlp

    def prefill(self,x,residual):
        residual = x if residual is None else x+residual
        mixed,cache = self.mixer.prefill(self.norm(residual))
        residual = residual+mixed
        return self.mlp(self.norm2(residual)),residual,cache

    def decode(self,x,residual,cache):
        residual = x if residual is None else x+residual
        mixed,cache = self.mixer.decode(self.norm(residual),cache)
        residual = residual+mixed
        return self.mlp(self.norm2(residual)),residual,cache


@dataclass
class HybridState:
    length: int
    layers: tuple


class MambaHybridLM(nn.Module):
    """One model with concrete mixer modules and no optional attention path."""
    def __init__(self, foundation, attention: Mapping[int,nn.Module], max_context=256):
        super().__init__()
        if len(foundation.backbone.layers)!=len(MIXER_LAYOUT):
            raise ValueError("Unexpected foundation depth")
        if {i:m.mode for i,m in attention.items()} != ATTENTION_LAYERS:
            raise ValueError("Replacement checkpoint does not match IQ architecture")
        self.max_context = max_context
        self.embedding = foundation.backbone.embedding
        self.norm_f = foundation.backbone.norm_f
        self.lm_head = foundation.lm_head
        self.layers = nn.ModuleList(
            HybridBlock(block, MIMOMixer(block.mixer) if kind=="mimo" else
                        CompressedMixer(attention[i],max_context))
            for i,(block,kind) in enumerate(zip(foundation.backbone.layers,MIXER_LAYOUT),1)
        )

    def encode(self, ids):
        if ids.ndim != 2 or ids.shape[0]!=1 or not 1<=ids.shape[1]<=self.max_context:
            raise ValueError("Expected one unpadded sequence within the context limit")
        x,residual = self.embedding(ids),None
        states = []
        for layer in self.layers:
            x,residual,state = layer.prefill(x,residual)
            states.append(state)
        return self.norm_f(x+residual),HybridState(ids.shape[1],tuple(states))

    def forward(self,ids):
        hidden,_ = self.encode(ids)
        return self.lm_head(hidden)

    def prefill(self,ids):
        hidden,cache = self.encode(ids)
        return self.lm_head(hidden[:,-1:]),cache

    def decode(self,ids,cache):
        if ids.shape != (1,1) or cache.length>=self.max_context:
            raise ValueError("Decode expects one token within the context limit")
        x,residual = self.embedding(ids),None
        states = []
        for layer,state in zip(self.layers,cache.layers,strict=True):
            x,residual,state = layer.decode(x,residual,state)
            states.append(state)
        return self.lm_head(self.norm_f(x+residual)),HybridState(cache.length+1,tuple(states))
