"""Shared IQ construction and alternating compressed-attention training/inference oracles."""
import copy, hashlib, inspect, json, re
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
from .config import LAYERS, ATTENTION_MODES, CSA_LAYERS, ARCHITECTURE, SCHEMA
from .cache import fp32_einsum, chronological_topk, fused_attention_values, canonical_index_projection
from iq_model.state.rotary_phase import phase_sincos, rotary_increment, rotary_phase_prefix
from iq_model.norm import _two_product, _two_sum, rms_norm_fp32
from iq_model.state.ssd_decay import (
    affine_decay_normalize,
    affine_decay_factors, affine_decay_from_log, compose_state_affine,
    canonical_softplus, heavy_tail_activation, trapezoid_coefficients,
)
from iq_model.attention.compressed import (CompressedSparseContextAttention, HeavilyCompressedContextAttention,
                                           compression_project, compression_pool, compressor_output_dtype)

def path_sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def attention_states(state):
    """Accept exactly six numeric-layer maps; never initialize missing layers."""
    attention=state.get('attention')
    if not isinstance(attention,dict) or len(attention)!=len(LAYERS) or set(map(str,attention))!=set(map(str,LAYERS)):
        raise RuntimeError('Expected exactly six layer-specific attention maps')
    return {int(k):v for k,v in attention.items()}

def migrate_fused_attention(state):
    """Map all retained tensors by exact parameter identity, no random weights.
    Each HCA layer keeps its own original HCA compressor and shared projections;
    its CSA/indexer tensors are deliberately not carried into the new model.
    """
    from iq_model.attention.compressed import CompressedContextConfig
    if state.get('schema')!=10: raise ValueError('expected fused schema 10')
    cfg=copy.deepcopy(state['config'])
    source=attention_states(state); result={}
    acfg={int(k):v for k,v in cfg['attention_config'].items()}
    hca_keys={'core.compressor_kv_proj.weight':'hca_kv.weight',
              'core.compressor_gate_proj.weight':'hca_gate.weight',
              'core.compressor_position_bias':'hca_bias',
              'core.compressor_kv_norm.weight':'hca_norm.weight'}
    for i,mode in ATTENTION_MODES.items():
        c=CompressedContextConfig(**acfg[i])
        if c.csa_compress_rate!=4 or c.hca_compress_rate!=128 or c.direct_token_indexer or c.normalize_candidate_nonrotary_only or c.projection_bias or c.attention_dropout:
            raise RuntimeError('Incompatible saved attention geometry at layer '+str(i))
        # Meta device derives exact destination parameter names/shapes without allocating random model weights.
        with torch.device('meta'):
            dest=AttentionMixer(c,mode).state_dict()
        mapped={}
        for name,expected in dest.items():
            src=hca_keys.get(name,name) if mode=='hca' else name
            value=source[i].get(src)
            if not torch.is_tensor(value) or value.shape!=expected.shape or not value.is_floating_point():
                raise RuntimeError(f'Incompatible fused parameter {i}.{src}')
            if not bool(torch.isfinite(value).all()): raise RuntimeError(f'Nonfinite fused parameter {i}.{src}')
            mapped[name]=value
        result[str(i)]=mapped
    cfg['architecture']=ARCHITECTURE
    cfg['attention_modes']={str(i):mode for i,mode in ATTENTION_MODES.items()}
    return cfg,result


def affine_tree_factors(log_a):
    """Build decay coefficients once on the small head/time tensors.

    Each level represents consecutive affine pairs. State coordinates
    are not involved in constructing these factors.
    """
    leaf,m,shift=affine_decay_from_log(log_a)
    levels=[(*leaf,torch.zeros_like(m))]
    low=torch.zeros_like(m)
    while m.shape[2]>1:
        pairs=m.shape[2]//2
        odd=slice(1,2*pairs,2); even=slice(0,2*pairs,2)
        a,b=m[:,:,odd],m[:,:,even]
        h,e=_two_product(a,b)
        h,l=_two_sum(h,(e+a*low[:,:,even])+b*low[:,:,odd])
        unscaled=shift[:,:,odd]+shift[:,:,even]
        m,shift=affine_decay_normalize(h,unscaled)
        low=l*torch.where(shift>unscaled,torch.full_like(l,2.0**48),torch.ones_like(l))
        relative=low/torch.where(m!=0,m,torch.ones_like(m))
        levels.append((*affine_decay_factors(m,shift),relative))
    return levels


def affine_lane_prefix(levels, level, highs, lows):
    """Work-efficient tree over static time lanes, no interleaved state banks.

    Pair independent maps, scan the half-length group, then fill intervening
    positions. The dependency depth is logarithmic, not a token-serial scan.
    """
    n=len(highs)
    if n==1:
        return highs,lows
    factors=list(zip(*(f.unbind(2) for f in levels[level])))
    ph=[];pl=[]
    for j in range(n//2):
        i=2*j
        h,l=compose_state_affine(factors[i+1],highs[i],lows[i],highs[i+1],lows[i+1])
        ph.append(h);pl.append(l)
    oh,ol=affine_lane_prefix(levels,level+1,ph,pl)
    eh=[highs[0]];el=[lows[0]]
    for j in range(n//2):
        eh.append(oh[j]);el.append(ol[j])
        i=2*j+2
        if i<n:
            h,l=compose_state_affine(factors[i],oh[j],ol[j],highs[i],lows[i])
            eh.append(h);el.append(l)
    return eh,el


def affine_bank_prefix(levels,level,h,l):
    """Keep larger tiles vectorized down to an eight-lane subtree.

    This is the same prefix tree, not a second mathematical formulation.
    The static lane microtree bounds compiler graph growth at T=16/32.
    """
    length=h.shape[2]
    if length<=8:
        hi,lo=affine_lane_prefix(levels,level,list(h.unbind(2)),list(l.unbind(2)))
        return torch.stack(hi,2),torch.stack(lo,2)
    pairs=length//2
    odd=slice(1,2*pairs,2); even=slice(0,2*pairs,2)
    ph,pl=compose_state_affine(tuple(f[:,:,odd] for f in levels[level]),
                              h[:,:,even],l[:,:,even],h[:,:,odd],l[:,:,odd])
    oh,ol=affine_bank_prefix(levels,level+1,ph,pl)
    count=(length+1)//2; nr=slice(2,None,2)
    nh,nl=compose_state_affine(tuple(f[:,:,nr] for f in levels[level]),
                              oh[:,:,:count-1],ol[:,:,:count-1],h[:,:,nr],l[:,:,nr])
    eh=torch.cat((h[:,:,:1],nh),2);el=torch.cat((l[:,:,:1],nl),2)
    rh=torch.stack((eh[:,:,:pairs],oh),3).flatten(2,3)
    rl=torch.stack((el[:,:,:pairs],ol),3).flatten(2,3)
    if length%2:
        rh=torch.cat((rh,eh[:,:,pairs:]),2);rl=torch.cat((rl,el[:,:,pairs:]),2)
    return rh,rl


def affine_state_prefix(log_a,cur,prev,initial,initial_low,logical_tokens):
    """State-first parallel affine prefix with one final rounded state bank.

    Rank GEMMs are outside the scan. On the production eight-token tile,
    the only full bank constructed after them is the rounded output bank.
    Retain the same high/low compensated arithmetic and logical prefixes.
    """
    levels=affine_tree_factors(log_a)
    update_hi,update_lo=_two_sum(cur[:,:,0],prev[:,:,0])
    first,first_low=compose_state_affine(tuple(f[:,:,0] for f in levels[0]),initial,initial_low,update_hi,update_lo)
    t=cur.shape[2]
    if t<=8:
        currents=cur.unbind(2);previous=prev.unbind(2)
        hi=[first];lo=[first_low]
        for i in range(1,t):
            h,l=_two_sum(currents[i],previous[i]);hi.append(h);lo.append(l)
        hi,lo=affine_lane_prefix(levels,0,hi,lo)
        return torch.stack(hi,2),lo[logical_tokens-1]
    h,l=_two_sum(cur[:,:,1:],prev[:,:,1:])
    h=torch.cat((first[:,:,None],h),2)
    l=torch.cat((first_low[:,:,None],l),2)
    h,l=affine_bank_prefix(levels,0,h,l)
    return h,l[:,:,logical_tokens-1]


def parallel_chunk(q, k, v, old_k, old_v, initial, log_a, beta, gamma, mimo_x, initial_low=None, *, logical_tokens=None):
    """State-first, parallel affine SSD scan for the Mamba-3 MIMO recurrence.

    q/k: B,T,R,N,S; v: B,T,N,P; initial: B,N,P,S. The current and
    previous-token trapezoidal outer products are built with rank GEMMs.
    Parallel prefix composition of affine maps (a, u): S -> a*S + u
    evaluates every causal state in O(log T) stages. Contract Q against
    that state, rather than separately contracting its contributions:
    distributing Q across large cancelling terms can erase a small
    representable state/readout. All lanes stay FP32; head tiles bound
    the state-bank workspace. No token-serial decode or architecture change.
    Passing initial_low returns the owning two-word state for continuation;
    omitting it requests a one-shot, rounded state snapshot only.
    """
    with torch.autocast(device_type=q.device.type,enabled=False):
        t,n=q.shape[1],q.shape[3]
        end=t if logical_tokens is None else logical_tokens
        if not 0<end<=t:
            raise ValueError('invalid logical SSD tile length')
        outputs=[]; states=[]; lows=[]
        carrying=initial_low is not None
        if initial_low is None: initial_low=torch.zeros_like(initial)
        # A state-first scan needs a temporary time-by-state bank. Bound each
        # contraction to sixteen heads rather than materializing the whole layer.
        for start in range(0,n,16):
            head_slice=slice(start,min(n,start+16))
            qn=q[:,:,:,head_slice].float().permute(0,3,1,2,4)
            kc=k[:,:,:,head_slice]
            if k.dtype==old_k.dtype:
                bank=torch.cat((old_k[:,:,head_slice][:,None],kc),1).float().permute(0,3,1,2,4)
                kn,pk=bank[:,:,1:],bank[:,:,:-1]
            else:
                kn=kc.float().permute(0,3,1,2,4)
                pk=torch.cat((old_k[:,:,head_slice][:,None],kc[:,:-1].to(old_k.dtype)),1).float().permute(0,3,1,2,4)
            w=mimo_x[head_slice].float()[None,:,None]
            vv=v[:,:,head_slice].float().permute(0,2,1,3).unsqueeze(3)*w
            previous_v=vv[:,:,:-1] if v.dtype==old_v.dtype else v[:,:-1,head_slice].to(old_v.dtype).float().permute(0,2,1,3).unsqueeze(3)*w
            pv=torch.cat((old_v[:,head_slice].float()[:,:,None,None,:]*w,previous_v),2)
            a=log_a[:,:,head_slice].float().transpose(1,2)[...,None,None]
            cur=torch.matmul((vv*gamma[:,:,head_slice].float().transpose(1,2)[...,None,None]).transpose(-1,-2),kn)
            prev=torch.matmul((pv*beta[:,:,head_slice].float().transpose(1,2)[...,None,None]).transpose(-1,-2),pk)
            u,low=affine_state_prefix(a,cur,prev,initial[:,head_slice].float(),initial_low[:,head_slice].float(),end)
            lows.append(low.clone(memory_format=torch.contiguous_format))
            out=torch.matmul(qn,u.transpose(-1,-2))
            outputs.append(out)
            # Select the last *logical* state, not a differently associated
            # padded prefix. This also gives an owning cache allocation.
            states.append(u[:,:,end-1].clone(memory_format=torch.contiguous_format))
        y=torch.cat(outputs,1) if len(outputs)>1 else outputs[0]
        final=torch.cat(states,1) if len(states)>1 else states[0]
        out=y.permute(0,2,3,1,4)
        if carrying:
            return out,final,torch.cat(lows,1) if len(lows)>1 else lows[0]
        return out,final


def mimo_rank_contract(gated, weight):
    """MIMO rank contraction on FP32 operands; round only after the rank sum."""
    with torch.autocast(device_type=gated.device.type,enabled=False):
        return torch.einsum('btrnp,rnp->btnp',gated.float(),weight.float())

def parallel_prefill_features(mixer, x, state=None, chunk_size=32, *, chunk_fn=None):
    """Candidate for IQ's Mamba3CPU checkpoint-compatible module on TPU/CUDA.
    Preserve native CUDA MIMO when already available. No CPU fallback.
    The chunk loop is bounded; the affine state scan has logarithmic depth.
    """
    from iq_model.state.mamba3_cpu import CPUMamba3State, project_mamba_inputs
    c=mixer.core; cfg=mixer.config
    if chunk_fn is None: chunk_fn=parallel_chunk
    b,t,d=x.shape
    if t==0: raise ValueError('Empty training sequence')
    if chunk_size<1: raise ValueError('Invalid chunk size')
    if state is None:
        state=CPUMamba3State.create(batch=b,config=cfg,device=x.device,kv_dtype=x.dtype)
    n,p,s,r=cfg.nheads,cfg.headdim,cfg.d_state,cfg.mimo_rank
    z,v,bk,cq,rawdt,rawa,rawtrap,rawangle=project_mamba_inputs(c.in_proj,x).split([c.d_inner,c.d_inner,s*r,s*r,n,n,n,c.num_rope_angles],-1)
    a=-heavy_tail_activation(rawa.float())
    a=a.clamp_max(-1e-4)
    dt=canonical_softplus(rawdt.float()+c.dt_bias)
    # Match native MIMO prefill: FP32 sigmoid on both signs, before scaling.
    # Computing the complement after rounding can erase the previous-token term.
    trap_logits=rawtrap.float()
    log_a=a*dt
    beta,gamma=trapezoid_coefficients(log_a,dt,trap_logits)
    # Shared compensated, modular phase update; no unbounded radian sum.
    increments, increments_low = rotary_increment(rawangle.unsqueeze(2), dt.unsqueeze(-1))
    angles, angles_low = rotary_phase_prefix(state.angle, state.angle_low, increments, increments_low)
    cos, sin = phase_sincos(angles, angles_low)
    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    pad=s//2-angles.shape[-1]
    if pad: cos=F.pad(cos,(0,pad),value=1); sin=F.pad(sin,(0,pad),value=0)
    # TorchTPU compiled backward requires a compact, zero-offset value lane.
    # Pack it once for all consumers, preserving autograd and the BF16 cast.
    v=v.reshape(b,t,n,p).clone(memory_format=torch.contiguous_format)
    z=z.reshape(b,t,n,p)
    def rotate(raw,norm,bias):
        y=norm(raw.reshape(b,t,r,1,s)).expand(-1,-1,-1,n,-1)
        dtype=y.dtype
        y=y.float()+bias.permute(1,0,2)[None,None]
        u,w=y.chunk(2,-1)
        return torch.cat((u*cos-w*sin,w*cos+u*sin),-1).to(dtype)
    q=rotate(cq,c.C_norm,c.C_bias); k=rotate(bk,c.B_norm,c.B_bias)
    outputs=[]; ss=state.ssm; low=state.ssm_low; pk=state.k; pv=state.v
    for start in range(0,t,chunk_size):
        sl=slice(start,min(t,start+chunk_size))
        operands=(q,k,v,log_a,beta,gamma)
        if start==0 and sl.stop==t:
            qt,kt,vt,at,bt,gt=operands
        else:
            qt,kt,vt,at,bt,gt=(
                u[:,sl].clone(memory_format=torch.contiguous_format)
                for u in operands
            )
        o,ss,low=chunk_fn(qt,kt,vt,pk,pv,ss,at,bt,gt,c.mimo_x,low)
        # Carry owning K/V snapshots rather than views into prior tiles.
        # clone is differentiable; do not detach recurrent state.
        pk=kt[:,-1].to(state.k.dtype).clone(memory_format=torch.contiguous_format)
        pv=vt[:,-1].to(state.v.dtype).clone(memory_format=torch.contiguous_format)
        outputs.append(o)
    o=torch.cat(outputs,1)
    xv=v.float().unsqueeze(2)*c.mimo_x.permute(1,0,2).float()[None,None]
    o=o+xv*c.D[None,None,None,:,None]
    if cfg.outproj_norm:
        y=c._postprocess(o.reshape(b*t,r,n,p),z.reshape(b*t,n,p)).reshape(b,t,n,p)
    else:
        zg=z.float().unsqueeze(2)*c.mimo_z.permute(1,0,2).float()[None,None]
        y=mimo_rank_contract(o*zg*zg.sigmoid(),c.mimo_o.permute(1,0,2).float())
    # The rank contraction must finish in FP32 before the projection cast.
    return y.reshape(b,t,c.d_inner),CPUMamba3State(angle=angles[:,-1].clone(memory_format=torch.contiguous_format),angle_low=angles_low[:,-1].clone(memory_format=torch.contiguous_format),ssm=ss,k=pk,v=pv,ssm_low=low)

def project_mamba_features(mixer, features, dtype):
    return mixer.core.out_proj(features.to(dtype))

def parallel_prefill(mixer, x, state=None, chunk_size=32, *, chunk_fn=None):
    from iq_model.state.mamba3_cpu import materialize_mimo_rank
    features,nxt=parallel_prefill_features(mixer,x,state,chunk_size,chunk_fn=chunk_fn)
    materialize_mimo_rank(features)
    return project_mamba_features(mixer,features,x.dtype),nxt

class AttentionMixer(nn.Module):
    def __init__(self,c,mode):
        super().__init__()
        if mode not in ('csa','hca','fused'): raise ValueError('invalid attention mode')
        if c.direct_token_indexer or c.normalize_candidate_nonrotary_only or c.attention_dropout:
            raise ValueError('unsupported IQ attention configuration')
        self.mode=mode
        cls=HeavilyCompressedContextAttention if mode=='hca' else CompressedSparseContextAttention
        self.core=cls(c)
        if mode=='fused':
            # Exact schema-10 parameter names and geometry; no migration or
            # initialization survives strict checkpoint loading.
            self.hca_bias=nn.Parameter(torch.zeros(c.hca_compress_rate,c.head_dim))
            self.hca_kv=nn.Linear(c.hidden_size,c.head_dim,bias=False)
            self.hca_gate=nn.Linear(c.hidden_size,c.head_dim,bias=False)
            self.hca_norm=copy.deepcopy(self.core.kv_norm)
    def hca_parameters(self):
        if self.mode=='fused': return self.hca_kv,self.hca_gate,self.hca_bias,self.hca_norm
        if self.mode=='hca':
            c=self.core
            return c.compressor_kv_proj,c.compressor_gate_proj,c.compressor_position_bias,c.compressor_kv_norm
        raise ValueError('Layer has no HCA compressor')
    def rope(self,x,pos,inverse=False):
        r=self.core.config.partial_rotary_dim
        freq=pos.float()[:,None]*self.core.rotary.inv_freq.float()[None,:]
        while freq.ndim<x.ndim-1: freq=freq.unsqueeze(-2)
        a,b=x[...,-r::2].float(),x[...,-r+1::2].float()
        co=freq.cos(); si=freq.sin()*(-1 if inverse else 1)
        return torch.cat((x[...,:-r],torch.stack((a*co-b*si,b*co+a*si),-1).flatten(-2).to(x.dtype)),dim=-1)
    def overlap(self,x,kvproj,gateproj,bias,norm,dim,rate,*,boundary=False):
        b,t,_=x.shape; n=t//rate; x=x[:,:n*rate]
        def project(layer,value):
            return canonical_index_projection(layer,value,fp32=True) if kvproj is getattr(self.core,"index_kv_proj",None) else compression_project(layer,value)
        kv=project(kvproj,x).reshape(b,n,rate,2*dim); gate=project(gateproj,x).reshape(b,n,rate,2*dim)+bias.float()
        k0,k1=kv.split(dim,-1); g0,g1=gate.split(dim,-1)
        k=torch.cat((torch.cat((torch.zeros_like(k0[:,:1]),k0[:,:-1]),1),k1),2)
        g=torch.cat((torch.cat((torch.full_like(g0[:,:1],float('-inf')),g0[:,:-1]),1),g1),2)
        summary=norm(compression_pool(k,g,2,compressor_output_dtype(x)))
        if boundary:
            return summary,k0[:,-1] if n else None,g0[:,-1] if n else None
        return summary
    def overlap_memory(self,x,kvproj,gateproj,bias,norm,dim,rate,pos,cache=None):
        n=x.shape[1]//rate
        if cache is None:
            return self.rope(self.overlap(x,kvproj,gateproj,bias,norm,dim,rate),pos[::rate][:n])
        summary,prev_k,prev_g=self.overlap(x,kvproj,gateproj,bias,norm,dim,rate,boundary=True)
        summary=self.rope(summary,pos[::rate][:n])
        tail=x[:,n*rate:]
        def project(layer):
            return canonical_index_projection(layer,tail,fp32=True) if kvproj is getattr(self.core,"index_kv_proj",None) else compression_project(layer,tail)
        cache.seed(summary,project(kvproj) if tail.shape[1] else None,project(gateproj) if tail.shape[1] else None,prev_k,prev_g)
        return summary
    def forward(self,x,query,target,retrieval,*,cache=None):
        c=self.core; z=c.config; b,t,_=x.shape; pos=torch.arange(t,device=x.device); batch=torch.arange(b,device=x.device)
        r=z.csa_compress_rate; h=z.hca_compress_rate
        if cache is not None and (self.training or b!=1 or cache.pos or t>cache.capacity):
            raise ValueError('invalid full-prefix cache seed')
        qr=c.q_a_norm(canonical_index_projection(c.q_a_proj,x) if self.mode!="hca" else c.q_a_proj(x)); q=c.q_b_proj(qr).reshape(b,t,z.num_attention_heads,z.head_dim)
        if z.normalize_query_output:q=c.q_b_norm(q)
        q=self.rope(q,pos); local=self.rope(c.kv_norm(c.kv_proj(x)),pos)
        assert not z.direct_token_indexer and not z.normalize_candidate_nonrotary_only
        if self.mode=='fused' and self.training: raise RuntimeError('Schema-10 fused attention is inference-only')
        csa=local[:,:0]; hca=local[:,:0]
        aux=x.new_zeros(b,dtype=torch.float32)
        if self.mode!='hca':
            assert c.index_q_proj is not None and c.index_weight_proj is not None
            csa=self.overlap_memory(x,c.compressor_kv_proj,c.compressor_gate_proj,c.compressor_position_bias,c.compressor_kv_norm,z.head_dim,r,pos,cache.csa if cache is not None else None)
            ik=self.overlap_memory(x,c.index_kv_proj,c.index_gate_proj,c.index_position_bias,c.index_kv_norm,z.index_head_dim,r,pos,cache.index if cache is not None else None)
            iq=self.rope(canonical_index_projection(c.index_q_proj,qr).reshape(b,t,z.index_n_heads,z.index_head_dim),pos)
            iw=canonical_index_projection(c.index_weight_proj,x).float()*z.index_n_heads**-0.5
            kpos=torch.arange(ik.shape[1],device=x.device)
            def index(qx,wx,qp):
                scores=F.relu(fp32_einsum('bqhd,bkd->bqhk',qx,ik))*z.index_head_dim**-0.5
                return (scores*wx.unsqueeze(-1)).sum(2).masked_fill(kpos[None,None,:]>=(qp+1)//r,-torch.inf)
            if self.training:
                if not ik.shape[1]:
                    raise ValueError('CSA training requires at least one completed group')
                scores=index(iq[batch,query][:,None],iw[batch,query][:,None],query[:,None,None]).squeeze(1)
                # Non-retrieval rows must have a finite loss even when the query has no completed group.
                scores=torch.where(retrieval[:,None].bool(),scores,torch.zeros_like(scores))
                aux=F.cross_entropy(scores,target,reduction='none')*retrieval
        if self.mode!='csa':
            kv,gate,bias,norm=self.hca_parameters()
            hx=x[:,:t//h*h]
            hk=compression_project(kv,hx).reshape(b,t//h,h,z.head_dim)
            hg=compression_project(gate,hx).reshape_as(hk)+bias.float()
            hca=self.rope(norm(compression_pool(hk,hg,2,local.dtype)),pos[::h][:t//h])
        if cache is not None:
            keep=min(t,cache.window)
            cache.local.index_copy_(1,pos[-keep:]%cache.window,local[:,-keep:])
            if self.mode!='csa':
                tail=x[:,t//h*h:]
                cache.hca.seed(hca,compression_project(kv,tail) if tail.shape[1] else None,compression_project(gate,tail) if tail.shape[1] else None)
        hpos=torch.arange(hca.shape[1],device=x.device)
        out=[]
        for start in range(0,t,128):
            end=min(t,start+128); p=pos[start:end]; qc=q[:,start:end]
            if self.mode!='hca' and csa.shape[1]:
                k=min(z.index_topk,csa.shape[1])
                if k==csa.shape[1]:
                    # Every completed group fits. The indexer only decides
                    # membership, so chronological order needs no score sort.
                    selected=csa[:,None].expand(b,end-start,-1,-1)
                    valid=kpos[None,None,:]<(p[None,:,None]+1)//r
                    valid=valid.expand(b,-1,-1)
                else:
                    scores=index(iq[:,start:end],iw[:,start:end],p[None,:,None])
                    top=chronological_topk(scores,k)
                    valid=top<(p[None,:,None]+1)//r; selected=csa[batch[:,None,None],top]
            else:
                selected=local[:,None,:0].expand(b,end-start,0,z.head_dim)
                valid=torch.zeros((b,end-start,0),device=x.device,dtype=torch.bool)
            lo=max(0,start-z.sliding_window+1); keys=local[:,lo:end]; lp=pos[lo:end]
            lm=(lp[None,:]<=p[:,None])&(lp[None,:]>p[:,None]-z.sliding_window)
            hm=hpos[None,None,None,:]<(p[None,:,None,None]+1)//h
            out.append(fused_attention_values(qc,keys,selected,hca,lm[None,:,None,:],valid[:,:,None,:],hm,c.sinks,c.scale))
        y=self.rope(torch.cat(out,1),pos,inverse=True).reshape(b*t,z.num_attention_heads,z.head_dim)
        return c.output(y).reshape(b,t,-1),aux

def checkpoint_attention_modes(state,*,mode):
    cfg=state['config']
    if state.get('schema')==10 and mode=='inference':
        if cfg.get('architecture')==ARCHITECTURE or ('attention_modes' in cfg and cfg['attention_modes']!={str(i):'fused' for i in LAYERS}):
            raise RuntimeError('Unexpected schema-10 architecture metadata')
        return dict.fromkeys(LAYERS,'fused')
    if state.get('schema')!=SCHEMA or cfg.get('architecture')!=ARCHITECTURE or cfg.get('attention_modes')!={str(i):kind for i,kind in ATTENTION_MODES.items()}:
        raise RuntimeError('Alternating checkpoint required; schema 10 is supported only for explicit fused inference')
    return ATTENTION_MODES


def build_model(state,device,dtype,*,target,token,artifact_path,mode='train'):
    from iq_model.attention.compressed import CompressedContextConfig
    from iq_model.state.mamba3_cpu import CPUConfig,Mamba3CPU,CPUMamba3State
    from iq_runtime import quantized_cpu as qcpu
    packed=target=='cpu_int8'
    if packed: qcpu.configure_engine()
    cfg=state['config']; att=attention_states(state)
    modes=checkpoint_attention_modes(state,mode=mode)
    aux_layers=len(LAYERS) if state['schema']==10 else len(CSA_LAYERS)
    foundation=cfg['foundation']; foundation_rev=cfg['foundation_revision']
    if not all(re.fullmatch(r'[0-9a-f]{40}',str(cfg[k])) for k in ('foundation_revision','tokenizer_revision')): raise RuntimeError('Foundation/tokenizer revisions must be immutable Git commits')
    tokenizer=AutoTokenizer.from_pretrained(cfg['tokenizer'],revision=cfg['tokenizer_revision'],token=token,trust_remote_code=False)
    base_path=hf_hub_download(foundation,'pytorch_model.bin',revision=foundation_rev,token=token)
    config_path=Path(hf_hub_download(foundation,'config.json',revision=foundation_rev,token=token))
    fcfg=json.loads(config_path.read_text())
    MODEL_ARTIFACTS={'checkpoint_schema':state['schema'],'attention_modes':{str(i):kind for i,kind in modes.items()},'foundation':foundation,'foundation_revision':foundation_rev,'foundation_weights_sha256':path_sha(base_path),'foundation_config_sha256':path_sha(config_path),'tokenizer':cfg['tokenizer'],'tokenizer_revision':cfg['tokenizer_revision'],'tokenizer_vocab_sha256':hashlib.sha256(json.dumps(tokenizer.get_vocab(),sort_keys=True).encode()).hexdigest()}
    tmp=artifact_path.with_suffix('.tmp'); tmp.write_text(json.dumps(MODEL_ARTIFACTS,indent=2)); tmp.replace(artifact_path)
    assert fcfg['n_layer']==24 and fcfg['d_model']==2048 and fcfg['vocab_size']==128256
    base=torch.load(base_path,map_location='cpu',weights_only=True,mmap=True)
    if 'state_dict' in base: base=base['state_dict']
    assert 'backbone.embedding.weight' in base and 'backbone.norm_f.weight' in base
    acfg={int(k):v for k,v in cfg['attention_config'].items()}
    class Block(nn.Module):
        norm_weight: torch.Tensor
        norm2_weight: torch.Tensor
        mlp_fc1_weight: torch.Tensor
        mlp_fc2_weight: torch.Tensor
        mixer: AttentionMixer | Mamba3CPU

        def __init__(self,i,base):
            super().__init__(); self.i=i; p=f'backbone.layers.{i-1}.'
            for k in ('norm.weight','norm2.weight','mlp.fc1.weight','mlp.fc2.weight'):
                if packed and k.startswith('mlp.'):
                    setattr(self,k.replace('.weight','_int8').replace('.','_'),qcpu.linear(base[p+k]))
                else: self.register_buffer(k.replace('.','_'),base[p+k].to(device=device,dtype=dtype),persistent=False)
            if i in LAYERS:
                a=acfg[i]; assert isinstance(a,dict)
                if a.get('csa_compress_rate',4)!=4 or a.get('hca_compress_rate',128)!=128: raise RuntimeError('Incorrect compression rates')
                self.mixer=AttentionMixer(CompressedContextConfig(**a),modes[i]); self.mixer.load_state_dict(att[i],strict=True); self.mixer.to(device=device,dtype=torch.float32)
            else:
                s=fcfg['ssm_cfg']; self.mixer=Mamba3CPU(CPUConfig(d_model=fcfg['d_model'],num_layers=24,d_state=s['d_state'],headdim=s['headdim'],mimo_rank=s['mimo_rank'],expand=s['expand'],rope_fraction=s['rope_fraction'],chunk_size=8,outproj_norm=s['is_outproj_norm']),layer_idx=i-1,dtype=dtype,device='cpu')
                self.mixer.core.load_state_dict({k[len(p+'mixer.'):]:v for k,v in base.items() if k.startswith(p+'mixer.')},strict=True)
                self.mixer.requires_grad_(False).to(device)
                if packed: qcpu.quantize_mamba(self.mixer)
        def forward(self,res,query,target,retrieval):
            x=rms_norm_fp32(res.to(dtype),self.norm_weight,eps=1e-5)
            if self.i in LAYERS:
                assert isinstance(self.mixer, AttentionMixer)
                y,aux=self.mixer(x,query,target,retrieval)
            else:
                assert isinstance(self.mixer, Mamba3CPU)
                st=CPUMamba3State.create(x.shape[0],self.mixer.config,device=x.device,kv_dtype=x.dtype); ys=[]
                # Projection and SSD are bounded to 8-token chunks, not a token-wise recurrence.
                with torch.autocast(device_type=device.type,enabled=False):
                    for piece in x.split(8,dim=1):
                        y,st=parallel_prefill(self.mixer,piece,st,chunk_size=8); ys.append(y)
                y=torch.cat(ys,1); aux=x.new_zeros(x.shape[0],dtype=torch.float32)
            res=res+y.float(); z=rms_norm_fp32(res.to(dtype),self.norm2_weight,eps=1e-5)
            a,g=F.linear(z,self.mlp_fc1_weight).chunk(2,-1)
            return res+F.linear(a*F.silu(g),self.mlp_fc2_weight).float(),aux
    class Model(nn.Module):
        embedding: torch.Tensor
        final_norm: torch.Tensor
        head: torch.Tensor

        def __init__(self,base):
            super().__init__(); self.blocks=nn.ModuleList([Block(i,base) for i in range(1,25)])
            self.vocab_size=fcfg['vocab_size']; self.hidden_size=fcfg['d_model']; self.packed_int8=packed
            if packed: self.embedding_int8=qcpu.embedding(base['backbone.embedding.weight'])
            else: self.register_buffer('embedding',base['backbone.embedding.weight'].to(device=device,dtype=dtype),persistent=False)
            self.register_buffer('final_norm',base['backbone.norm_f.weight'].to(device=device,dtype=dtype),persistent=False)
            head=base.get('lm_head.weight',base['backbone.embedding.weight'])
            emb=base['backbone.embedding.weight']
            tied=(head.shape==emb.shape and head.stride()==emb.stride() and head.data_ptr()==emb.data_ptr())
            if packed: self.head_int8=qcpu.linear(head)
            else: self.register_buffer('head',self.embedding if tied else head.to(device=device,dtype=dtype),persistent=False)
        def forward(self,ids,query,target,retrieval):
            x=F.embedding(ids,self.embedding).float(); aux=x.new_zeros(ids.shape[0])
            for block in self.blocks:
                x,a=(recompute(block,x,query,target,retrieval,use_reentrant=False) if self.training else block(x,query,target,retrieval)); aux=aux+a.float()
            return rms_norm_fp32(x.to(dtype),self.final_norm,eps=1e-5),aux/aux_layers
        def attention(self):
            from .training import cpu
            result = {}
            for i in LAYERS:
                block = self.blocks[i-1]
                assert isinstance(block, Block)
                assert isinstance(block.mixer, AttentionMixer)
                result[str(i)] = cpu(block.mixer.state_dict())
            return result
    model=Model(base)
    if any(model.blocks[i-1].mixer.mode!=kind for i,kind in modes.items()): raise RuntimeError('Wrong attention schedule')
    if state['schema']==10 and sum(p.numel() for p in model.parameters() if p.requires_grad)!=48_973_920:
        raise RuntimeError('Fused parameter count differs from schema-10 model')
    if mode=='inference': model.eval().requires_grad_(False)
    del base
    # Compile tensor contractions, not a giant unrolled sequence/optimizer graph.
    return model,tokenizer,cfg,MODEL_ARTIFACTS

# Independent full-prefix attention oracle: use the repository reference layer
# projections and explicitly constructed candidate banks (no production cache).
def original_attention_forward(self,x,query,target,retrieval):
    if self.training: raise RuntimeError('inference oracle only')
    c=self.core; z=c.config; pos=torch.arange(x.shape[1],device=x.device)
    outputs=[]
    for row in x:
        qr=c.q_a_norm(c.q_a_proj(row))
        q=c.q_b_proj(qr).reshape(row.shape[0],z.num_attention_heads,z.head_dim)
        if z.normalize_query_output: q=c.q_b_norm(q)
        q=c._rope(q,pos)
        local=c._rope(c.kv_norm(c.kv_proj(row)).unsqueeze(1),pos).squeeze(1)
        memory=c._compress_main(row,pos)
        if self.mode=='fused':
            h=z.hca_compress_rate; n=row.shape[0]//h
            hx=row[:n*h]; hk=compression_project(self.hca_kv,hx).reshape(n,h,z.head_dim)
            hg=compression_project(self.hca_gate,hx).reshape_as(hk)+self.hca_bias.float()
            hca=c._rope(self.hca_norm(compression_pool(hk,hg,1,local.dtype)).unsqueeze(1),pos[::h][:n]).squeeze(1)
        if self.mode!='hca':
            ik=c._index_keys(row,pos)
            iq=c._rope(c.index_q_proj(qr).reshape(row.shape[0],z.index_n_heads,z.index_head_dim),pos)
            iw=c.index_weight_proj(row).float()*z.index_n_heads**-0.5
        pieces=[]
        for start in range(0,row.shape[0],32):
            end=min(row.shape[0],start+32); p=pos[start:end]; count=end-start; lo=max(0,start-z.sliding_window+1)
            local_bank=local[lo:end].unsqueeze(0).expand(count,-1,-1)
            local_valid=(pos[lo:end][None,:]<=p[:,None])&(pos[lo:end][None,:]>p[:,None]-z.sliding_window)
            with torch.autocast(device_type=x.device.type,enabled=False):
                if self.mode!='hca':
                    valid=torch.arange(memory.shape[0],device=x.device)[None,:]<(p[:,None]+1)//z.csa_compress_rate
                    score=(torch.einsum('qhd,kd->qhk',iq[start:end].float(),ik.float()).relu()*z.index_head_dim**-0.5*iw[start:end,:,None]).sum(1)
                    order=score.masked_fill(~valid,-torch.inf).argsort(dim=-1,descending=True,stable=True)[:,:min(z.index_topk,memory.shape[0])]
                    long_bank=memory[order]; long_valid=valid.gather(1,order)
                else:
                    long_bank=memory.unsqueeze(0).expand(count,-1,-1)
                    long_valid=torch.arange(memory.shape[0],device=x.device)[None,:]<(p[:,None]+1)//z.hca_compress_rate
                banks: tuple[torch.Tensor, ...] = (local_bank,long_bank)
                masks: tuple[torch.Tensor, ...] = (local_valid,long_valid)
                if self.mode=='fused':
                    banks+= (hca.unsqueeze(0).expand(count,-1,-1),)
                    masks+= (torch.arange(hca.shape[0],device=x.device)[None,:]<(p[:,None]+1)//z.hca_compress_rate,)
                bank=torch.cat(banks,1).float()
                valid=torch.cat(masks,1)
                score=torch.einsum('qhd,qkd->qhk',q[start:end].float(),bank)*c.scale
                score=score.masked_fill(~valid[:,None,:],-torch.inf)
                sink=c.sinks.float()[None,:,None].expand(count,-1,1)
                weight=torch.cat((score,sink),-1).softmax(-1)[...,:-1].to(local.dtype)
                pieces.append(torch.einsum('qhk,qkd->qhd',weight.float(),bank).to(local.dtype))
        outputs.append(c.output(c._rope(torch.cat(pieces),pos,inverse=True)))
    return torch.stack(outputs),x.new_zeros(x.shape[0],dtype=torch.float32)

ORIGINAL_ATTENTION_SHA = hashlib.sha256(inspect.getsource(original_attention_forward).encode()).hexdigest()
