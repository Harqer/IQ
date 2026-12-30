"""Inference-only cache for separate IQ CSA/HCA attention layers.
Single request, batch=1, bounded logical capacity, page-backed append-only history.
No model weights, new learned parameters, or hosted inference dependencies.
"""
import torch
import functools, math
from typing import Callable
from torch.nn import functional as F
from .backend import precision_scope, eager_scope, compile_inference_graph
from iq_model.norm import rms_norm_fp32
from iq_model.attention.compressed import compression_project, compression_pool


def fp32_einsum(equation, *operands):
    """Autocast must be disabled, not just float() on operands."""
    with torch.autocast(device_type=operands[0].device.type, enabled=False):
        return torch.einsum(equation, *(x.float() for x in operands))


def fused_attention_values(q,keys,selected,hca,local_mask,csa_mask,hca_mask,sinks,scale):
    """Use the same FP32 pool contractions for prefill and decode.

    Compute local, CSA and HCA contributions independently, then add them
    in that order before the final dtype conversion. A one-token packed
    GEMM changes the FP32 summation order and can cross a BF16 midpoint.
    Keep the trained attention graph and its rounded probabilities intact.
    Shared local/HCA banks are never replicated over query positions.
    """
    with torch.autocast(device_type=q.device.type,enabled=False):
        q32,local32,csa32,hca32=q.float(),keys.float(),selected.float(),hca.float()
        sl=torch.einsum('bqhd,bkd->bqhk',q32,local32)*scale
        if local_mask is not None:
            sl=sl.masked_fill(~local_mask,-torch.inf)
        sc=(torch.einsum('bqhd,bqkd->bqhk',q32,csa32)*scale).masked_fill(~csa_mask,-torch.inf) if selected.shape[2] else sl[...,:0]
        sh=(torch.einsum('bqhd,bkd->bqhk',q32,hca32)*scale).masked_fill(~hca_mask,-torch.inf) if hca.shape[1] else sl[...,:0]
        sink=sinks.float()[None,None,:,None].expand(q.shape[0],q.shape[1],-1,1)
        logits=torch.cat((sl,sc,sh,sink),-1)
        wl,wc,wh,_=logits.softmax(-1).to(keys.dtype).split((keys.shape[1],selected.shape[2],hca.shape[1],1),-1)
        y=torch.einsum('bqhk,bkd->bqhd',wl.float(),local32)
        if selected.shape[2]: y=y+torch.einsum('bqhk,bqkd->bqhd',wc.float(),csa32)
        if hca.shape[1]: y=y+torch.einsum('bqhk,bkd->bqhd',wh.float(),hca32)
        return y.to(keys.dtype)


def chronological_topk(scores, k):
    """Select the same top-k membership, with ties won by earlier positions.

    Emit indices in chronological order: indexer scores select membership
    only, not attention weights. Using the physical/ranked order instead
    changes floating-point reduction order between cache and full prefix.
    """
    if not 0 <= k <= scores.shape[-1]:
        raise ValueError('invalid top-k')
    if k == 0:
        return torch.empty((*scores.shape[:-1], 0), device=scores.device, dtype=torch.long)
    threshold = scores.topk(k, dim=-1, sorted=False).values.amin(-1, keepdim=True)
    greater = scores > threshold
    tied = scores == threshold
    keep = greater | (tied & (tied.cumsum(-1) <= k - greater.sum(-1, keepdim=True)))
    positions = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.int32)
    priority = torch.where(keep, -positions, torch.iinfo(torch.int32).min)
    return priority.topk(k, dim=-1, sorted=True).indices


def stable_topk(scores, k):
    """Score-ordered top-k for the independent selection contract."""
    idx = chronological_topk(scores, k)
    return idx.gather(-1, scores.gather(-1, idx).argsort(dim=-1, descending=True, stable=True))


def chronological_ring_positions(pos, window, device):
    """Physical ring slots ordered by absolute position, including masked tail."""
    offsets = torch.arange(window, device=device)
    start = (pos + 1 - window).clamp_min(0)
    return (start + offsets) % window


def recurrent_step(mixer, x, state):
    """Device-native tensor recurrence with FP32 state arithmetic."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        y, nxt = mixer.core.step(x[:, 0], state)
    return y[:, None], nxt


# The existing core is the authority for the recurrent equations. Keep a
# stable session-owned allocation rather than replacing it with views/clones.
def store_recurrent_state(dst, src):
    for key in ('angle','angle_low','ssm','ssm_low','k','v'):
        a,b=getattr(dst,key),getattr(src,key)
        if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
            raise RuntimeError('recurrent cache contract changed: '+key)
        a.copy_(b)


def dense_mamba_decode_features(block,residual,state,step,dtype):
    """Single-token recurrence with a real FP32 output before the projection."""
    x=rms_norm_fp32(residual.to(dtype),block.norm_weight,eps=1e-5)
    with torch.autocast(device_type=x.device.type,enabled=False):
        features,nxt=step(block.mixer.core,x[:,0],state)
    store_recurrent_state(state,nxt)
    return features[:,None]


def dense_mamba_decode_output(block,residual,features,dtype):
    # Preserve projection, FP32 residual and MLP fusion in the second graph.
    return residual_mlp(block,dense_mamba_prefill_projection(block,residual,features,dtype),dtype)


def dense_mamba_decode(block,residual,state,step,dtype,*,feature_graph=dense_mamba_decode_features,output_graph=dense_mamba_decode_output):
    from iq_model.state.mamba3_cpu import materialize_mimo_rank
    features=feature_graph(block,residual,state,step,dtype)
    if features.dtype!=torch.float32:
        raise RuntimeError('Mamba rank contraction must return FP32')
    if feature_graph is dense_mamba_decode_features:
        materialize_mimo_rank(features)
    return output_graph(block,residual,features,dtype)


def dense_mamba_prefill_features(block,residual,state,prefill,chunk_tokens,dtype):
    """Bounded MIMO graph ending at the FP32 rank contraction, before BF16."""
    x=rms_norm_fp32(residual.to(dtype),block.norm_weight,eps=1e-5)
    with torch.autocast(device_type=x.device.type,enabled=False):
        return prefill(block.mixer,x,state,chunk_size=chunk_tokens)

def dense_mamba_prefill_projection(block,residual,features,dtype):
    """Apply the original rounding boundary and projection, then FP32 residual."""
    from .model import project_mamba_features
    with torch.autocast(device_type=features.device.type,enabled=False):
        return residual+project_mamba_features(block.mixer,features,dtype).float()


def prefill_mamba_block(block,residual,state,prefill,tile_fn,project_fn,mlp_fn,tile_tokens,chunk_tokens,dtype):
    """Schedule bounded compiled tiles; preserve full-prefix MLP GEMM geometry."""
    dst=state
    outputs=[]
    compiled_boundary = (tile_fn is not dense_mamba_prefill_features
                         or project_fn is not dense_mamba_prefill_projection)
    for piece in residual.split(tile_tokens,dim=1):
        # split() returns views with position-dependent storage offsets.
        # Even a contiguous view can retain its offset and trigger a new
        # Dynamo specialization. Own one bounded tile outside both graphs,
        # preserving all values, the true tail length and the FP32 boundary.
        if compiled_boundary:
            piece=piece.clone(memory_format=torch.contiguous_format)
        features,state=tile_fn(block,piece,state,prefill,chunk_tokens,dtype)
        if features.dtype!=torch.float32:
            raise RuntimeError('Mamba rank contraction must return FP32')
        if tile_fn is dense_mamba_prefill_features:
            from iq_model.state.mamba3_cpu import materialize_mimo_rank
            materialize_mimo_rank(features)
        outputs.append(project_fn(block,piece,features,dtype))
    store_recurrent_state(dst,state)
    return mlp_fn(block,outputs[0] if len(outputs)==1 else torch.cat(outputs,1),dtype)


def dense_attention_decode(block,residual,state,p,emit_csa,emit_hca,dtype):
    """Compile attention, both norms, residuals and MLP as one fixed-shape block."""
    x=rms_norm_fp32(residual.to(dtype),block.norm_weight,eps=1e-5)
    y=state.static_decode(block.mixer,x,p,emit_csa,emit_hca)
    return residual_mlp(block,residual+y.float(),dtype)


def stop_token_ids(tokenizer):
    eos=tokenizer.eos_token_id
    return set(eos if isinstance(eos,(list,tuple)) else ([] if eos is None else [eos]))


def verified_trajectory(record,maximum,stop):
    if not isinstance(record,dict): return False
    ids=record.get('verified_ids',())
    return (isinstance(ids,(list,tuple)) and 0<len(ids)<=maximum and
            record.get('checked_steps')==len(ids) and
            not any(i in stop for i in ids[:-1]) and
            (len(ids)==maximum or ids[-1] in stop))


def residual_mlp(block,residual,dtype,packed=False):
    z=rms_norm_fp32(residual.to(dtype),block.norm2_weight,eps=1e-5)
    a,g=(block.mlp_fc1_int8(z) if packed else F.linear(z,block.mlp_fc1_weight)).chunk(2,-1)
    activation=a*F.silu(g)
    return residual+(block.mlp_fc2_int8(activation) if packed else F.linear(activation,block.mlp_fc2_weight)).float()


def prefill_recurrent(mixer,x,state,prefill,tile_tokens,chunk_tokens=8):
    """One projection per bounded tile; configurable bounded SSD scan."""
    dst=state
    outputs=[]
    for piece in x.split(tile_tokens,dim=1):
        y,state=prefill(mixer,piece,state,chunk_size=chunk_tokens)
        outputs.append(y)
    store_recurrent_state(dst,state)
    return outputs[0] if len(outputs)==1 else torch.cat(outputs,1)


def native_token_statistics(logits):
    """Native TPU/CPU reductions; avoid materializing a full log-softmax output."""
    maximum,token=logits.max(dim=0)
    logprob=-(logits-maximum).exp().sum().log()
    return torch.stack((token.float(),torch.isfinite(logits).all().float(),logprob))


def select_token(logits):
    """Deterministic greedy token and normalized logprob with one host transfer."""
    # IQ's vocab fits exactly in float32; both paths reject non-finite inputs.
    if logits.ndim!=1 or logits.dtype!=torch.float32 or not 0<logits.numel()<=2**24:
        raise ValueError('invalid FP32 logits shape or token transport range')
    if logits.device.type=='cuda':
        from .cuda_reduction import reduce_token
        statistics=reduce_token(logits)
    else:
        statistics=native_token_statistics(logits)
    chosen,finite,logprob=statistics.cpu().tolist()
    if not finite or not math.isfinite(logprob): raise FloatingPointError('Nonfinite generation logits')
    return int(chosen),logprob


SUMMARY_PAGE_ROWS = 256


class SummaryPages:
    """Resident compressed rows, allocated in independent bounded pages.

    Logical offsets are unchanged by allocation. No historical page is moved,
    evicted, quantized or resized. The existing attention contractions consume
    a contiguous chronological view (temporary, not persistent).
    """
    def __init__(self, capacity: int, dim: int, device: torch.device,
                 dtype: torch.dtype, page_rows: int = SUMMARY_PAGE_ROWS):
        if (any(type(v) is not int for v in (capacity,dim,page_rows))
            or capacity < 0 or dim <= 0 or page_rows <= 0):
            raise ValueError("invalid summary page geometry")
        self.capacity, self.dim, self.page_rows = capacity, dim, page_rows
        self.device, self.dtype = device, dtype
        self.element_size = torch.empty((), dtype=dtype).element_size()
        self.pages: list[torch.Tensor] = []
        self.used = 0

    def resident_rows(self, count: int) -> int:
        if type(count) is not int or not 0 <= count <= self.capacity:
            raise ValueError("compressor capacity exceeded")
        return min(self.capacity, ((count + self.page_rows - 1) // self.page_rows) * self.page_rows)

    def reserve(self, count: int) -> None:
        rows = self.resident_rows(count)
        needed = (rows + self.page_rows - 1) // self.page_rows
        while len(self.pages) < needed:
            start = len(self.pages) * self.page_rows
            self.pages.append(torch.zeros((1, min(self.page_rows, self.capacity - start), self.dim),
                                          device=self.device, dtype=self.dtype))

    def write(self, start: int, rows: torch.Tensor) -> None:
        if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[2] != self.dim or rows.dtype != self.dtype:
            raise ValueError("invalid summary rows")
        end = start + rows.shape[1]
        if type(start) is not int or not 0 <= start <= end <= self.capacity:
            raise ValueError("compressor capacity exceeded")
        if start != self.used:
            raise ValueError("summary write must append at the committed boundary")
        self.reserve(end)
        offset = 0
        while start < end:
            page, slot = divmod(start, self.page_rows)
            n = min(end - start, self.pages[page].shape[1] - slot)
            self.pages[page][:, slot:slot+n].copy_(rows[:, offset:offset+n])
            start += n
            offset += n
        self.used = end

    def values(self, count: int) -> torch.Tensor:
        self.resident_rows(count)
        if count > self.used:
            raise RuntimeError("summary rows not committed")
        if count == 0:
            return torch.empty((1, 0, self.dim), device=self.device, dtype=self.dtype)
        n = (count + self.page_rows - 1) // self.page_rows
        tail = count - (n - 1) * self.page_rows
        if n == 1:
            return self.pages[0][:, :tail]
        return torch.cat((*self.pages[:n-1], self.pages[n-1][:, :tail]), dim=1)

    def stage(self, count: int) -> torch.Tensor:
        """Fixed-capacity transient bank for the unchanged compiled graph.

        Shape does not depend on page count; no recompile at page boundaries.
        Copy valid history only, then zero the masked unused suffix. The graph
        writes at most one new row, which is committed back by the caller.
        """
        self.resident_rows(count)
        if count != self.used:
            raise RuntimeError("static summary boundary mismatch")
        if len(self.pages) == 1 and self.pages[0].shape[1] == self.capacity:
            # The single page is already the exact static graph geometry.
            return self.pages[0]
        out = torch.empty((1, self.capacity, self.dim), device=self.device, dtype=self.dtype)
        offset = 0
        for page in self.pages:
            n = min(count - offset, page.shape[1])
            if n <= 0:
                break
            out[:, offset:offset+n].copy_(page[:, :n])
            offset += n
        if offset != count:
            raise RuntimeError("summary pages not resident")
        out[:,count:].zero_()
        return out

    def bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.pages)

    def expected_bytes(self, count: int) -> int:
        return self.resident_rows(count) * self.dim * self.element_size


class CompressorCache:
    def __init__(self, rate, dim, capacity, device, dtype, overlap, *, page_rows=SUMMARY_PAGE_ROWS):
        self.rate, self.dim, self.overlap = rate, dim, overlap
        width = dim * (2 if overlap else 1)
        self.bank = SummaryPages(capacity//rate, dim, device, dtype, page_rows)
        self.pool: torch.Tensor | None = None  # transient static-graph staging only
        self.pending_k = torch.zeros((1, rate, width), device=device, dtype=torch.float32)
        self.pending_g = torch.zeros((1, rate, width), device=device, dtype=torch.float32)
        self.prev_k = torch.zeros((1, rate, dim), device=device, dtype=torch.float32) if overlap else None
        self.prev_g = torch.full((1, rate, dim), -torch.inf, device=device, dtype=torch.float32) if overlap else None
        self.count = self.tail = 0

    def seed(self, summaries, pending_k=None, pending_g=None, previous_k=None, previous_g=None):
        """Install canonical full-prefix summaries into an empty compressor."""
        if self.count or self.tail:
            raise RuntimeError('compressor already initialized')
        count=summaries.shape[1]
        if count>self.bank.capacity or summaries.dtype!=self.bank.dtype:
            raise ValueError('invalid prefill summaries')
        if (pending_k is None)!=(pending_g is None):
            raise ValueError('incomplete pending projections')
        tail=0 if pending_k is None else pending_k.shape[1]
        if tail>=self.rate or (pending_k is not None and (pending_k.shape!=pending_g.shape or not pending_k.is_floating_point())):
            raise ValueError('invalid pending projections')
        if self.overlap and count:
            assert self.prev_k is not None and self.prev_g is not None
            if previous_k is None or previous_g is None:
                raise ValueError('missing overlap boundary')
            self.prev_k.copy_(previous_k)
            self.prev_g.copy_(previous_g)
        self.bank.write(0,summaries)
        if tail:
            self.pending_k[:,:tail].copy_(pending_k)
            self.pending_g[:,:tail].copy_(pending_g)
        self.count,self.tail=count,tail

    def append(self, kv, gate, bias, norm, rope):
        # Raw projections are saved, not hidden states. Only a bounded tail survives.
        r, d = self.rate, self.dim
        assert kv.shape == gate.shape
        kv=kv.float()
        if kv.shape[1]==1:
            # Decode writes directly into its existing tail, not a growing tensor.
            self.pending_k[:,self.tail:self.tail+1].copy_(kv)
            self.pending_g[:,self.tail:self.tail+1].copy_(gate)
            self.tail+=1
            if self.tail<r: return
            k,g=self.pending_k,self.pending_g
        else:
            k = torch.cat((self.pending_k[:, :self.tail], kv), dim=1) if self.tail else kv
            g = torch.cat((self.pending_g[:, :self.tail], gate.float()), dim=1) if self.tail else gate.float()
        n, tail = divmod(k.shape[1], r)
        if self.count+n > self.bank.capacity: raise ValueError('compressor capacity exceeded')
        if n:
            kfull = k[:, :n*r].reshape(1,n,r,-1)
            gfull = g[:, :n*r].reshape_as(kfull) + bias.float()
            if self.overlap:
                assert self.prev_k is not None and self.prev_g is not None
                k0,k1 = kfull.split(d,-1); g0,g1 = gfull.split(d,-1)
                kk = torch.cat((torch.cat((self.prev_k[:,None], k0[:,:-1]),1),k1),2)
                gg = torch.cat((torch.cat((self.prev_g[:,None], g0[:,:-1]),1),g1),2)
                self.prev_k.copy_(k0[:,-1]); self.prev_g.copy_(g0[:,-1])
            else:
                kk,gg = kfull,gfull
            summary = norm(compression_pool(kk,gg,2,self.bank.dtype))
            pos = torch.arange(self.count,self.count+n,device=kv.device)*r
            self.bank.write(self.count,rope(summary,pos))
            self.count += n
        if tail:
            self.pending_k[:,:tail].copy_(k[:,n*r:]); self.pending_g[:,:tail].copy_(g[:,n*r:])
        self.tail = tail


    def static_append(self, kv, gate, bias, norm, rope, pos, emit):
        r, d = self.rate, self.dim
        assert self.pool is not None
        slot=(pos % r).reshape(1)
        self.pending_k.index_copy_(1,slot,kv.float())
        self.pending_g.index_copy_(1,slot,gate.float())
        if emit:
            k=self.pending_k; g=self.pending_g+bias.float()
            if self.overlap:
                assert self.prev_k is not None and self.prev_g is not None
                k0,k1=k.split(d,-1); g0,g1=g.split(d,-1)
                kk=torch.cat((self.prev_k,k1),1); gg=torch.cat((self.prev_g,g1),1)
                self.prev_k.copy_(k0); self.prev_g.copy_(g0)
            else:
                kk,gg=k,g
            summary=norm(compression_pool(kk,gg,1,self.pool.dtype,keepdim=True))
            group=(pos//r).reshape(1)
            self.pool.index_copy_(1,group,rope(summary,group*r))

    def values(self):
        return self.bank.values(self.count)

    def prepare_static(self):
        if self.pool is not None:
            raise RuntimeError("static staging already active")
        self.pool = self.bank.stage(self.count)

    def finish_static(self, next_count):
        if self.pool is None or next_count not in (self.count, self.count + 1):
            raise RuntimeError("invalid static cache commit")
        if next_count > self.count:
            # Source may already be the sole physical page; copying the same
            # row is harmless and keeps one append/commit invariant.
            self.bank.write(self.count, self.pool[:, self.count:next_count])
        self.pool = None

    def fixed_bytes(self):
        return sum(t.numel()*t.element_size() for t in
                   (self.pending_k, self.pending_g, self.prev_k, self.prev_g) if t is not None)


class AttentionCache:
    def __init__(self, mixer, capacity, device, dtype, *, page_rows=SUMMARY_PAGE_ROWS):
        z = mixer.core.config
        if z.direct_token_indexer or z.normalize_candidate_nonrotary_only:
            raise ValueError('unsupported compressed attention configuration')
        self.capacity, self.pos, self.window = capacity, 0, z.sliding_window
        self.local = torch.zeros((1,self.window,z.head_dim),device=device,dtype=dtype)
        self.mode=mixer.mode
        if self.mode not in ('csa','hca','fused'): raise ValueError('invalid attention mode')
        self.csa = CompressorCache(z.csa_compress_rate,z.head_dim,capacity,device,dtype,True,page_rows=page_rows) if self.mode!='hca' else None
        self.index = CompressorCache(z.csa_compress_rate,z.index_head_dim,capacity,device,dtype,True,page_rows=page_rows) if self.mode!='hca' else None
        self.hca = CompressorCache(z.hca_compress_rate,z.head_dim,capacity,device,dtype,False,page_rows=page_rows) if self.mode!='csa' else None

    def compressors(self):
        return tuple((name,comp) for name,comp in (('csa',self.csa),('index',self.index),('hca',self.hca)) if comp is not None)

    def emits(self):
        return tuple(comp is not None and (self.pos+1)%comp.rate==0 for comp in (self.csa,self.hca))

    def prefill(self,m,x):
        """Use the canonical attention forward and seed its cache in one pass."""
        if self.pos or x.shape[0]!=1 or not 0<x.shape[1]<=self.capacity or m.training:
            raise ValueError('invalid attention prefill')
        q=torch.tensor([x.shape[1]-1],device=x.device)
        target=torch.zeros(1,device=x.device,dtype=torch.long)
        retrieval=torch.zeros(1,device=x.device)
        y,_=m(x,q,target,retrieval,cache=self)
        self.pos=x.shape[1]
        return y

    def forward(self,m,x):
        c,z=m.core,m.core.config; b,t,_=x.shape
        assert b==1 and 0<t<=self.window and self.pos+t<=self.capacity
        p=torch.arange(self.pos,self.pos+t,device=x.device)
        qr=c.q_a_norm(c.q_a_proj(x)); q=c.q_b_proj(qr).reshape(b,t,z.num_attention_heads,z.head_dim)
        if z.normalize_query_output: q=c.q_b_norm(q)
        q=m.rope(q,p); local=m.rope(c.kv_norm(c.kv_proj(x)),p)
        assert local.dtype==self.local.dtype
        # Retain old local history until the entire chunk has attended to it.
        decode=t==1
        if decode:
            self.local[:,self.pos%self.window:self.pos%self.window+1].copy_(local)
            # The ring's physical order differs from chronological order after
            # wraparound; valid attention candidates must retain the prefill order.
            first=max(0,self.pos+1-self.window)
            slots=torch.arange(first,self.pos+1,device=x.device)%self.window
            keys=self.local.index_select(1,slots)
            keypos=None # all resident positions are visible to this query
        else:
            lp=torch.arange(max(0,self.pos-self.window+1),self.pos,device=x.device)
            keys=torch.cat((self.local.index_select(1,lp%self.window),local),1) if self.pos else local
            keypos=torch.cat((lp,p))
        if self.csa is not None:
            assert self.index is not None
            self.csa.append(compression_project(c.compressor_kv_proj,x),compression_project(c.compressor_gate_proj,x),c.compressor_position_bias,c.compressor_kv_norm,m.rope)
            self.index.append(compression_project(c.index_kv_proj,x),compression_project(c.index_gate_proj,x),c.index_position_bias,c.index_kv_norm,m.rope)
            assert self.csa.count==self.index.count==(self.pos+t)//z.csa_compress_rate
        if self.hca is not None:
            kv,gate,bias,norm=m.hca_parameters()
            self.hca.append(compression_project(kv,x),compression_project(gate,x),bias,norm,m.rope)
            assert self.hca.count==(self.pos+t)//z.hca_compress_rate
        hca=self.hca.values() if self.hca is not None else local[:,:0]
        if self.csa is None:
            selected=local[:,None,:0].expand(b,t,0,z.head_dim)
            valid=torch.zeros((b,t,0),device=x.device,dtype=torch.bool)
        else:
            assert self.index is not None
            if self.index.count>z.index_topk:
                ik=self.index.values()
                iq=m.rope(c.index_q_proj(qr).reshape(b,t,z.index_n_heads,z.index_head_dim),p)
                iw=c.index_weight_proj(x).float()*z.index_n_heads**-0.5
                scores=F.relu(fp32_einsum('bqhd,bkd->bqhk',iq,ik))*z.index_head_dim**-0.5
                allowed=torch.arange(self.index.count,device=x.device)[None,:]<(p[:,None]+1)//z.csa_compress_rate
                scores=(scores*iw.unsqueeze(-1)).sum(2).masked_fill(~allowed[None],-torch.inf)
                top=chronological_topk(scores,z.index_topk)
                valid=top<(p[None,:,None]+1)//z.csa_compress_rate
                selected=self.csa.values()[torch.arange(b,device=x.device)[:,None,None],top]
            else:
                selected=self.csa.values()[:,None].expand(b,t,-1,-1)
                valid=(torch.arange(self.csa.count,device=x.device)[None,None,:]<(p[None,:,None]+1)//z.csa_compress_rate)
        lm=None if keypos is None else ((keypos[None,:]<=p[:,None])&(keypos[None,:]>p[:,None]-self.window))[None,:,None,:]
        hm=torch.arange(hca.shape[1],device=x.device)[None,:]<(p[:,None]+1)//z.hca_compress_rate
        y=fused_attention_values(q,keys,selected,hca,lm,valid[:,:,None,:],hm[None,:,None,:],c.sinks,c.scale)
        y=c.output(m.rope(y,p,inverse=True).reshape(b*t,z.num_attention_heads,z.head_dim)).reshape(b,t,-1)
        if not decode: self.local.index_copy_(1,p%self.window,local)
        self.pos+=t
        return y


    def static_decode(self,m,x,p,emit_csa,emit_hca):
        """Fixed-shape tensor graph; absolute position is a tensor, not a guard.
        Three scheduled variants: ordinary, CSA boundary, CSA/HCA boundary
        (four variants if rates are not nested). Invalid slots are initialized
        to zero and masked; no data-dependent slicing or scalar host reads.
        """
        c,z=m.core,m.core.config
        qr=c.q_a_norm(c.q_a_proj(x)); q=c.q_b_proj(qr).reshape(1,1,z.num_attention_heads,z.head_dim)
        if z.normalize_query_output: q=c.q_b_norm(q)
        q=m.rope(q,p); local=m.rope(c.kv_norm(c.kv_proj(x)),p)
        self.local.index_copy_(1,p%self.window,local)
        if self.csa is not None:
            assert self.index is not None
            self.csa.static_append(compression_project(c.compressor_kv_proj,x),compression_project(c.compressor_gate_proj,x),c.compressor_position_bias,c.compressor_kv_norm,m.rope,p,emit_csa)
            self.index.static_append(compression_project(c.index_kv_proj,x),compression_project(c.index_gate_proj,x),c.index_position_bias,c.index_kv_norm,m.rope,p,emit_csa)
        if self.hca is not None:
            kv,gate,bias,norm=m.hca_parameters()
            self.hca.static_append(compression_project(kv,x),compression_project(gate,x),bias,norm,m.rope,p,emit_hca)
        slots=chronological_ring_positions(p,self.window,x.device)
        keys=self.local.index_select(1,slots)
        if self.hca is not None:
            assert self.hca.pool is not None
        hca=self.hca.pool if self.hca is not None else local[:,:0]
        assert hca is not None
        if self.csa is None:
            selected=local[:,None,:0]
            valid=torch.zeros((1,1,0),device=x.device,dtype=torch.bool)
        else:
            assert self.index is not None and self.index.pool is not None and self.csa.pool is not None
            ik=self.index.pool
            allowed=torch.arange(ik.shape[1],device=x.device)<(p+1)//z.csa_compress_rate
            if ik.shape[1]>z.index_topk:
                iq=m.rope(c.index_q_proj(qr).reshape(1,1,z.index_n_heads,z.index_head_dim),p)
                iw=c.index_weight_proj(x).float()*z.index_n_heads**-0.5
                scores=(F.relu(fp32_einsum('bqhd,bkd->bqhk',iq,ik))*z.index_head_dim**-0.5*iw.unsqueeze(-1)).sum(2)
                top=chronological_topk(scores.masked_fill(~allowed,-torch.inf),z.index_topk)
                selected=self.csa.pool[:,top.reshape(-1)].unsqueeze(1)
                valid=top<(p+1)//z.csa_compress_rate
            else:
                selected=self.csa.pool[:,None]; valid=allowed[None,None]
        lm=torch.arange(self.window,device=x.device)<(p+1).clamp(max=self.window)
        hm=torch.arange(hca.shape[1],device=x.device)<(p+1)//z.hca_compress_rate
        y=fused_attention_values(q,keys,selected,hca,lm,valid[:,:,None,:],hm,c.sinks,c.scale)
        return c.output(m.rope(y,p,inverse=True).reshape(1,z.num_attention_heads,z.head_dim)).reshape(1,1,-1)

    def decode(self,m,x,compiled=None):
        if self.pos>=self.capacity: raise ValueError('attention capacity exceeded')
        p=torch.tensor([self.pos],device=x.device,dtype=torch.long)
        ec,eh=self.emits()
        fn=compiled if compiled is not None else self.static_decode
        self.prepare_static()
        try:
            y=fn(m,x,p,ec,eh)
            self.advance()
            return y
        finally:
            self.release_static()

    def prepare_static(self):
        if self.pos >= self.capacity:
            raise ValueError("attention capacity exceeded")
        try:
            for _,comp in self.compressors():
                comp.prepare_static()
        except BaseException:
            self.release_static()
            raise

    def release_static(self):
        for _,comp in self.compressors():
            comp.pool = None

    def advance(self):
        for _,comp in self.compressors():
            count,tail=divmod(self.pos+1,comp.rate)
            comp.finish_static(count)
            comp.count,comp.tail=count,tail
        self.pos+=1

    def bytes(self):
        return self.local.numel()*self.local.element_size() + sum(
            comp.fixed_bytes()+comp.bank.bytes() for _,comp in self.compressors())

    def expected_bytes(self, position):
        if not 0<=position<=self.capacity:
            raise ValueError("invalid cache position")
        return self.local.numel()*self.local.element_size() + sum(
            comp.fixed_bytes()+comp.bank.expected_bytes(position//comp.rate)
            for _,comp in self.compressors())

    def check_storage(self):
        if any((comp.count,comp.tail)!=divmod(self.pos,comp.rate)
               or comp.bank.used!=comp.count or comp.pool is not None
               for _,comp in self.compressors()) or self.bytes()!=self.expected_bytes(self.pos):
            raise RuntimeError("attention page accounting mismatch")

def attention_bank_geometry(mixer):
    z=mixer.core.config
    geometry: list[tuple[int,int,bool]]=[]
    if mixer.mode!='hca':
        geometry.extend(((z.csa_compress_rate,z.head_dim,True),(z.csa_compress_rate,z.index_head_dim,True)))
    if mixer.mode!='csa':
        geometry.append((z.hca_compress_rate,z.head_dim,False))
    return geometry


def attention_staging_budget(model, capacity, dtype, attention_layers):
    """Conservative one-layer dense scratch bound; not persistent cache."""
    size=torch.empty((),dtype=dtype).element_size()
    return max((sum(capacity//rate*dim*size for rate,dim,_ in attention_bank_geometry(b.mixer))
                for b in model.blocks if b.i in attention_layers),default=0)


def cache_budget(model, capacity, dtype, attention_layers):
    size = torch.empty((), dtype=dtype).element_size()
    total = 0
    for b in model.blocks:
        if b.i in attention_layers:
            z = b.mixer.core.config
            total += z.sliding_window*z.head_dim*size
            for rate,dim,overlap in attention_bank_geometry(b.mixer):
                total += capacity//rate*dim*size + rate*dim*(2 if overlap else 1)*8
                if overlap: total += rate*dim*8
        else:
            c = b.mixer.config
            total += 4*c.nheads*(2*c.num_rope_angles+2*c.headdim*c.d_state) + size*c.nheads*(c.mimo_rank*c.d_state+c.headdim)
    return total

def fixed_ssd_chunk(fn, size, q, k, v, old_k, old_v, initial, log_a, beta, gamma, mimo_x, initial_low=None):
    """Fixed-size compiled SSD tile; padding is neutral and never becomes logical tokens."""
    t=q.shape[1]
    if not 0<t<=size:
        raise ValueError('invalid compiled SSD tile length')
    def pad(x):
        if t==size: return x.contiguous()
        return torch.cat((x,x.new_zeros((x.shape[0],size-t,*x.shape[2:]))),dim=1).contiguous()
    args=(pad(q),pad(k),pad(v),old_k.contiguous(),old_v.contiguous(),initial.contiguous(),pad(log_a),pad(beta),pad(gamma),mimo_x.contiguous())
    result=fn(*args,logical_tokens=t) if initial_low is None else fn(*args,initial_low.contiguous(),logical_tokens=t)
    return (result[0][:,:t],*result[1:])


class IQSession:
    """Explicit per-request ownership. Failed sessions cannot resume partial writes."""
    def __init__(self,model,capacity,device,dtype,parallel_prefill,state_type,attention_layers,trace=None,static_decode=False,compile_backend=None,cache_capacity=None,prefill_tile_tokens=64,mamba_compile_backend=None,mamba_prefill_compile_backend=None,ssd_chunk_fn=None,attention_precision="HIGHEST",deferred_fusion=False,ssd_chunk_tokens=8):
        self.model,self.capacity,self.device,self.dtype=model,capacity,device,dtype
        self.parallel_prefill,self.state_type,self.attention_layers=parallel_prefill,state_type,set(attention_layers)
        self.attention_precision=attention_precision; self.deferred_fusion=deferred_fusion
        self.mamba_prefill_tile=None
        self.mamba_prefill_features=None
        self.mamba_prefill_projection=None
        self.mamba_prefill_mlp=None
        if mamba_prefill_compile_backend is not None:
            if ssd_chunk_fn is None: raise ValueError('compiled Mamba prefill requires the canonical SSD chunk function')
            if getattr(model,'packed_int8',False): raise ValueError('packed CPU model cannot use compiled Mamba prefill')
            # Inline the original padded SSD contraction in the larger graph;
            # do not nest another compiled executable inside this capture.
            chunk=functools.partial(fixed_ssd_chunk,ssd_chunk_fn,ssd_chunk_tokens)
            self.parallel_prefill=functools.partial(parallel_prefill,chunk_fn=chunk)
            from .model import parallel_prefill_features
            self.mamba_prefill_features=functools.partial(parallel_prefill_features,chunk_fn=chunk)
            # Expose the FP32 rank result as an actual executable output. Folding
            # its BF16 cast into the reduction lowered rank products prematurely
            # on the captured v5e TPU graph. Leave other fusions intact.
            self.mamba_prefill_tile=compile_inference_graph(dense_mamba_prefill_features,mamba_prefill_compile_backend)
            self.mamba_prefill_projection=compile_inference_graph(dense_mamba_prefill_projection,mamba_prefill_compile_backend)
            self.mamba_prefill_mlp=compile_inference_graph(residual_mlp,mamba_prefill_compile_backend)
        self.trace=trace; self.pos=0; self.valid=True; self.states={}; self.static_decode=static_decode
        if type(prefill_tile_tokens) is not int or prefill_tile_tokens not in (8,16,32,64,128): raise ValueError('invalid prefill tile')
        packed=getattr(model,'packed_int8',False)
        # Dynamic CPU quantization can use input-dependent scales; preserve its original tiling.
        self.prefill_tile_tokens=8 if packed else prefill_tile_tokens
        if type(ssd_chunk_tokens) is not int or ssd_chunk_tokens not in (8,16,32) or ssd_chunk_tokens>prefill_tile_tokens: raise ValueError("invalid SSD scan chunk")
        self.ssd_chunk_tokens=8 if packed else ssd_chunk_tokens
        self.mamba_steps={}
        self.attention_decode=compile_inference_graph(dense_attention_decode,compile_backend) if static_decode and compile_backend is not None else None
        self.mamba_decode: Callable[..., torch.Tensor] | None=dense_mamba_decode
        if mamba_compile_backend is not None and not packed:
            self.mamba_decode=functools.partial(dense_mamba_decode,
                feature_graph=compile_inference_graph(dense_mamba_decode_features,mamba_compile_backend),
                output_graph=compile_inference_graph(dense_mamba_decode_output,mamba_compile_backend))
        alloc_capacity=capacity if cache_capacity is None else cache_capacity
        if alloc_capacity<capacity: raise ValueError("allocation smaller than session")
        if capacity<=0: raise ValueError('capacity must be positive')
        expected=cache_budget(model,alloc_capacity,dtype,self.attention_layers)
        if device.type=='cuda':
            free,_=torch.cuda.mem_get_info(device)
            staging=attention_staging_budget(model,alloc_capacity,dtype,self.attention_layers)
            if expected+staging > free: raise MemoryError(f'cache and staging need {expected+staging} bytes; free VRAM {free}')
        for b in model.blocks:
            if b.i in self.attention_layers:
                if alloc_capacity>b.mixer.core.config.max_position_embeddings: raise ValueError('capacity exceeds architecture')
                self.states[b.i]=AttentionCache(b.mixer,alloc_capacity,device,dtype)
                if static_decode and alloc_capacity<max(comp.rate for _,comp in self.states[b.i].compressors()): raise ValueError("static cache requires at least one slot per compressor")
            else:
                self.states[b.i]=state_type.create(1,b.mixer.config,device=device,kv_dtype=dtype)
                if not packed:
                    step=type(b.mixer.core).step_features
                    self.mamba_steps[b.i]=step

        self.allocated_bytes=expected  # maximum admitted resident bytes, not preallocated
        self.check_storage()

    def bytes(self):
        total=0
        for state in self.states.values():
            total+=state.bytes() if isinstance(state,AttentionCache) else sum(v.numel()*v.element_size() for v in (state.angle,state.angle_low,state.ssm,state.ssm_low,state.k,state.v))
        return total

    def check_storage(self):
        expected=self.allocated_bytes
        for state in self.states.values():
            if isinstance(state,AttentionCache):
                if state.pos!=self.pos:
                    raise RuntimeError("attention position contract violated")
                state.check_storage()
                expected-=state.expected_bytes(state.capacity)-state.expected_bytes(state.pos)
        if self.bytes()!=expected:
            raise RuntimeError("cache allocation accounting mismatch")

    def close(self): self.valid=False; self.states.clear(); self.mamba_steps.clear(); self.mamba_decode=None; self.attention_decode=None; self.parallel_prefill=None; self.mamba_prefill_tile=None; self.mamba_prefill_features=None; self.mamba_prefill_projection=None; self.mamba_prefill_mlp=None

    @torch.inference_mode()
    def run(self,ids, *, check_finite=True, prefill_observer=None, decode_observer=None):
        if not self.valid: raise RuntimeError('cache invalidated; create a new session')
        if not ids or self.pos+len(ids)>self.capacity: raise ValueError('invalid input or cache capacity exceeded')
        if self.pos and len(ids)!=1: raise ValueError('decode accepts exactly one token after prefill')
        if prefill_observer is not None and (self.pos or getattr(self.model,'packed_int8',False)):
            raise ValueError('prefill observer requires a fresh dense session')
        if decode_observer is not None and (not self.pos or getattr(self.model,'packed_int8',False)):
            raise ValueError('decode observer requires an initialized dense session')
        observer=decode_observer if self.pos else prefill_observer
        vocab=self.model.vocab_size if hasattr(self.model,"vocab_size") else self.model.embedding.shape[0]
        if any(type(i) is not int or not 0<=i<vocab for i in ids): raise ValueError('invalid token ID')
        try:
            with eager_scope(self.device,self.deferred_fusion), precision_scope(self.device), torch.autocast(device_type=self.device.type,dtype=self.dtype,enabled=self.device.type in ('cuda','tpu')):
                tokens=torch.tensor([ids],device=self.device,dtype=torch.long)
                packed=getattr(self.model,"packed_int8",False)
                x=(self.model.embedding_int8(tokens) if packed else F.embedding(tokens,self.model.embedding)).float()
                for b in self.model.blocks:
                    if self.trace: self.trace('layer.start',layer=b.i,pos=self.pos,tokens=len(ids))
                    state=self.states[b.i]
                    if observer is not None: residual=x
                    if b.i not in self.attention_layers and self.pos and len(ids)==1 and not packed:
                        assert self.mamba_decode is not None
                        x=self.mamba_decode(b,x,state,self.mamba_steps[b.i],self.dtype)
                        if observer is not None: observer(b,residual,x)
                        if self.trace:
                            if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                            self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                        continue
                    if b.i in self.attention_layers and self.static_decode and self.pos and self.attention_decode is not None:
                        p=torch.tensor([state.pos],device=self.device,dtype=torch.long)
                        ec,eh=state.emits()
                        if state.pos!=self.pos or state.pos>=state.capacity: raise RuntimeError('attention position contract violated')
                        state.prepare_static()
                        try:
                            with precision_scope(self.device,self.attention_precision):
                                x=self.attention_decode(b,x,state,p,ec,eh,self.dtype)
                            state.advance()
                        finally:
                            state.release_static()
                        if observer is not None: observer(b,residual,x)
                        if self.trace:
                            if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                            self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                        continue
                    if b.i not in self.attention_layers and not self.pos and self.mamba_prefill_tile is not None:
                        x=prefill_mamba_block(b,x,state,self.mamba_prefill_features,self.mamba_prefill_tile,self.mamba_prefill_projection,self.mamba_prefill_mlp,
                                              self.prefill_tile_tokens,self.ssd_chunk_tokens,self.dtype)
                        if observer is not None: observer(b,residual,x)
                        if self.trace:
                            if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                            self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                        continue
                    norm=rms_norm_fp32(x.to(self.dtype),b.norm_weight,eps=1e-5)
                    if b.i in self.attention_layers:
                        assert state.pos==self.pos
                        with precision_scope(self.device,self.attention_precision):
                            if not self.pos and not packed:
                                y=state.prefill(b.mixer,norm)
                            elif self.static_decode and self.pos:
                                y=state.decode(b.mixer,norm)
                            else:
                                y=torch.cat([state.forward(b.mixer,piece) for piece in norm.split(min(128,state.window),dim=1)],1)
                    else:
                        with torch.autocast(device_type=self.device.type,enabled=False):
                            if self.pos and len(ids)==1:
                                y,nxt=recurrent_step(b.mixer,norm,state)
                                store_recurrent_state(state,nxt)
                            else:
                                y=prefill_recurrent(b.mixer,norm,state,self.parallel_prefill,self.prefill_tile_tokens,self.ssd_chunk_tokens)
                    x=residual_mlp(b,x+y.float(),self.dtype,packed)
                    if observer is not None: observer(b,residual,x)
                    if self.trace:
                        if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                        self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                hidden=rms_norm_fp32(x[:,-1].to(self.dtype),self.model.final_norm,eps=1e-5)
                logits=(self.model.head_int8(hidden) if packed else F.linear(hidden,self.model.head)).float().squeeze(0)
            if check_finite and not torch.isfinite(logits).all().item(): raise FloatingPointError('nonfinite logits')
            self.pos+=len(ids)
            self.check_storage()
            if self.trace: self.trace('cache.advance',position=self.pos,bytes=self.bytes(),max_bytes=self.allocated_bytes)
            return logits
        except BaseException:
            self.close(); raise
