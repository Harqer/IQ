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
    """Schedule bounded compiled SSD tiles; apply MLP to the caller's prefix tile."""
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


def dense_attention_decode(block,residual,state,p,emit_csa,emit_hca,dtype,kernels=None):
    """Page-aware block with separately compiled fixed-shape tensor kernels."""
    x=(attention_input_norm if kernels is None else kernels.norm)(block,residual,dtype)
    y=state.static_decode(block.mixer,x,p,emit_csa,emit_hca,kernels)
    return (residual_mlp if kernels is None else kernels.mlp)(block,residual+y.float(),dtype)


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
HYBRID_PREFILL_TOKENS = 128


class SummaryPages:
    """Resident compressed rows, allocated in independent bounded pages.

    Logical offsets are unchanged by allocation. No historical page is moved,
    evicted, quantized or resized. Decode traverses resident pages directly.
    A contiguous logical view is reserved for serialization and diagnostics.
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

    def live_pages(self):
        """Yield chronological pages and live row counts, without copying."""
        for start in range(0,self.used,self.page_rows):
            page=self.pages[start//self.page_rows]
            yield start,page,min(page.shape[1],self.used-start)

    def attention_pages(self):
        """Canonical 256-row contraction tiles, independent of storage layout.

        Default full resident pages are used directly. A short physical tail
        or nondefault restored layout is reblocked one tile at a time. This
        keeps FP32 reduction geometry (and checkpoint replay) deterministic
        without historical-bank staging or capacity-dependent padding.
        """
        for start in range(0,self.used,SUMMARY_PAGE_ROWS):
            n=min(SUMMARY_PAGE_ROWS,self.used-start)
            if self.page_rows==SUMMARY_PAGE_ROWS:
                page=self.pages[start//SUMMARY_PAGE_ROWS]
                if page.shape[1]==SUMMARY_PAGE_ROWS:
                    yield start,page,n
                    continue
            tile=torch.zeros((1,SUMMARY_PAGE_ROWS,self.dim),device=self.device,dtype=self.dtype)
            copied=0
            while copied<n:
                i,slot=divmod(start+copied,self.page_rows)
                page=self.pages[i]
                length=min(n-copied,page.shape[1]-slot)
                tile[:,copied:copied+length].copy_(page[:,slot:slot+length])
                copied+=length
            yield start,tile,n

    def snapshot_cpu(self):
        """Serialize the logical prefix directly to host storage page by page."""
        out=torch.empty((1,self.used,self.dim),device='cpu',dtype=self.dtype)
        for start,page,n in self.live_pages():
            out[:,start:start+n].copy_(page[:,:n].to("cpu"))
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
            summary=norm(compression_pool(kk,gg,1,self.bank.dtype,keepdim=True))
            group=(pos//r).reshape(1)
            return rope(summary,group*r)
        return None

    def values(self):
        return self.bank.values(self.count)

    def commit_static(self, summary, position):
        count,tail=divmod(position,self.rate)
        if count-self.count != int(summary is not None):
            raise RuntimeError("invalid static cache commit")
        if summary is not None:
            self.bank.write(self.count,summary)
        self.count,self.tail=count,tail

    def fixed_bytes(self):
        return sum(t.numel()*t.element_size() for t in
                   (self.pending_k, self.pending_g, self.prev_k, self.prev_g) if t is not None)


INDEX_PROJECTION_ROWS=8


def canonical_index_projection(projection,x,*,fp32=False):
    """Fixed contraction geometry for selection-sensitive linear projections.

    A sub-ULP change in an index score can switch top-k membership. Use
    the same row geometry for a full prefix, arbitrary chunks and decode.
    Padding is zero, only logical output rows survive, and each real token
    is projected exactly once. Main attention/MLP projections stay unchanged.
    """
    project=compression_project if fp32 else lambda layer,value:layer(value)
    if x.shape[1]==0:
        return project(projection,x)
    outputs=[]
    for piece in x.split(INDEX_PROJECTION_ROWS,dim=1):
        n=piece.shape[1]
        if n<INDEX_PROJECTION_ROWS:
            piece=F.pad(piece,(0,0,0,INDEX_PROJECTION_ROWS-n))
        else:
            piece=piece.clone(memory_format=torch.contiguous_format)
        outputs.append(project(projection,piece)[:,:n])
    return outputs[0] if len(outputs)==1 else torch.cat(outputs,1)


def page_index_scores(iq, iw, page):
    return (F.relu(fp32_einsum('bqhd,bkd->bqhk',iq,page))*page.shape[-1]**-0.5*iw.unsqueeze(-1)).sum(2)


def page_attention_scores(q, page, scale):
    return fp32_einsum('bqhd,bkd->bqhk',q,page)*scale


def page_attention_sum(weights, page):
    return fp32_einsum('bqhk,bkd->bqhd',weights,page)


def paged_csa_selection(csa, index, iq, iw, p, topk, score_fn=page_index_scores):
    """Merge chronological page-local candidates by global index score.

    Never concatenate all historical vectors. At most topk plus one page
    participates in a merge. Future or uncommitted slots are excluded.
    """
    if csa.count!=index.count:
        raise RuntimeError("CSA and index page geometry mismatch")
    b,t=1,p.numel()
    k=min(topk,csa.count)
    best_scores=iq.new_empty((b,t,0),dtype=torch.float32)
    best_ids=p.new_empty((b,t,0))
    best_values=iq.new_empty((b,t,0,csa.dim),dtype=csa.bank.dtype)
    for (start,keys,n),(idx_start,ik,idx_n) in zip(csa.bank.attention_pages(),index.bank.attention_pages(),strict=True):
        if (start,n)!=(idx_start,idx_n):
            raise RuntimeError("CSA and index page boundary mismatch")
        ids=torch.arange(start,start+n,device=p.device).view(1,1,n).expand(b,t,n)
        allowed=ids<(p.view(1,t,1)+1)//csa.rate
        # Scores do not select membership when the entire live bank fits.
        scores=score_fn(iq,iw,ik)[...,:n] if csa.count>topk else best_scores.new_zeros((b,t,n))
        scores=scores.masked_fill(~allowed,-torch.inf)
        values=keys[:,:n,None,:].transpose(1,2).expand(b,t,n,csa.dim)
        scores=torch.cat((best_scores,scores),-1)
        ids=torch.cat((best_ids,ids),-1)
        values=torch.cat((best_values,values),2)
        take=chronological_topk(scores,min(k,scores.shape[-1]))
        best_scores=scores.gather(-1,take)
        best_ids=ids.gather(-1,take)
        best_values=values.gather(2,take[...,None].expand(-1,-1,-1,csa.dim))
    return best_values,best_ids<(p.view(1,t,1)+1)//csa.rate


def merge_softmax_normalizer(maximum, total, correction, scores):
    """Merge a tile into a stable FP32 global softmax normalizer.

    Rescale old mass into the new maximum's frame. Compensation limits
    accumulation drift across many HCA pages. An all-masked tile adds zero.
    """
    if scores.shape[-1]==0:
        return maximum,total,correction
    updated_max=torch.maximum(maximum,scores.amax(-1,keepdim=True))
    anchor=torch.where(torch.isneginf(updated_max),0.,updated_max)
    rescale=(maximum-anchor).exp()
    prior=total*rescale
    mass=(scores-anchor).exp().sum(-1,keepdim=True)
    adjusted=mass-correction*rescale
    updated=prior+adjusted
    return updated_max,updated,(updated-prior)-adjusted


def rounded_attention_weights(scores, maximum, reciprocal, dtype):
    # Preserve IQ's training boundary: round normalized probabilities,
    # not unnormalized exponentials as in the one-pass FlashAttention kernel.
    return ((scores-maximum).exp()*reciprocal).to(dtype)


def hca_page_scores(q,page,start,n,p,rate,scale,score_fn):
    allowed=torch.arange(start,start+n,device=p.device)<(p[:,None]+1)//rate
    return score_fn(q,page,scale)[...,:n].masked_fill(~allowed[None,:,None,:],-torch.inf)


def paged_attention_values(q, keys, selected, hca, p, local_mask, csa_mask, sinks, scale,
                           score_fn=page_attention_scores, sum_fn=page_attention_sum):
    """Two-pass global softmax with bounded score/value tile workspace.

    Local and selected CSA scores are bounded by the window and top-k.
    HCA pages contribute to one global normalizer, including the zero-value
    attention sink. Recompute each HCA tile to consume normalized, rounded
    probabilities instead of retaining the history's entire scalar array.
    """
    sl=score_fn(q,keys,scale)
    if local_mask is not None:
        sl=sl.masked_fill(~local_mask,-torch.inf)
    sc=(fp32_einsum('bqhd,bqkd->bqhk',q,selected)*scale).masked_fill(~csa_mask,-torch.inf) if selected.shape[2] else sl[...,:0]
    sink=sinks.float()[None,None,:,None].expand(q.shape[0],q.shape[1],-1,1)
    local_n,selected_n=keys.shape[1],selected.shape[2]
    # Within one contraction tile, preserve the trainer's single softmax.
    # Separately summing local and HCA mass can flip a BF16 midpoint even
    # with identical scores. Only multi-tile banks require a streamed sum.
    single = hca is not None and 0 < hca.count <= SUMMARY_PAGE_ROWS
    if hca is None or not hca.count or single:
        if single:
            start,page,n=next(hca.bank.attention_pages())
            sh=hca_page_scores(q,page,start,n,p,hca.rate,scale,score_fn)
            logits=torch.cat((sl,sc,sh,sink),-1)
        else:
            logits=torch.cat((sl,sc,sink),-1)
        probs=logits.softmax(-1).to(keys.dtype)
        wl=probs[...,:local_n]
        wc=probs[...,local_n:local_n+selected_n]
    else:
        maximum=sink
        total=(~torch.isneginf(sink)).float()
        correction=torch.zeros_like(total)
        for scores in (sl,sc):
            maximum,total,correction=merge_softmax_normalizer(maximum,total,correction,scores)
        for start,page,n in hca.bank.attention_pages():
            scores=hca_page_scores(q,page,start,n,p,hca.rate,scale,score_fn)
            maximum,total,correction=merge_softmax_normalizer(maximum,total,correction,scores)
        reciprocal=total.reciprocal()
        wl=rounded_attention_weights(sl,maximum,reciprocal,keys.dtype)
        wc=rounded_attention_weights(sc,maximum,reciprocal,keys.dtype)
    y=sum_fn(wl.clone(memory_format=torch.contiguous_format),keys)
    if selected_n:
        y=y+fp32_einsum('bqhk,bqkd->bqhd',wc,selected)
    if single:
        wh=probs[...,local_n+selected_n:-1]
        weights=F.pad(wh,(0,page.shape[1]-n))
        y=y+sum_fn(weights.clone(memory_format=torch.contiguous_format),page)
    elif hca is not None and hca.count:
        value_total=torch.zeros_like(y)
        error=torch.zeros_like(y)
        for start,page,n in hca.bank.attention_pages():
            scores=hca_page_scores(q,page,start,n,p,hca.rate,scale,score_fn)
            w=rounded_attention_weights(scores,maximum,reciprocal,keys.dtype)
            if n<page.shape[1]:
                w=F.pad(w,(0,page.shape[1]-n))
            term=sum_fn(w.clone(memory_format=torch.contiguous_format),page)-error
            updated=value_total+term
            error=(updated-value_total)-term
            value_total=updated
        y=y+value_total
    return y.to(keys.dtype)


class PagedAttentionKernels:
    """Compile tensor-only operations, never a Python loop over a page list."""
    def __init__(self,backend=None):
        def kernel(fn):
            return fn if backend is None else compile_inference_graph(fn,backend)
        self.features=kernel(AttentionCache.static_features)
        self.index_scores=kernel(page_index_scores)
        self.scores=kernel(page_attention_scores)
        self.value_sum=kernel(page_attention_sum)
        self.output=kernel(attention_output)
        self.norm=kernel(attention_input_norm)
        self.mlp=kernel(residual_mlp)


def attention_output(m,y,p):
    z=m.core.config
    return m.core.output(m.rope(y,p,inverse=True).reshape(-1,z.num_attention_heads,z.head_dim)).reshape(y.shape[0],y.shape[1],-1)


def attention_input_norm(block,residual,dtype):
    return rms_norm_fp32(residual.to(dtype),block.norm_weight,eps=1e-5)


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
        """Dense, independent full-prefix seed retained for qualification."""
        if self.pos or x.shape[0]!=1 or not 0<x.shape[1]<=self.capacity or m.training:
            raise ValueError('invalid attention prefill')
        q=torch.tensor([x.shape[1]-1],device=x.device)
        target=torch.zeros(1,device=x.device,dtype=torch.long)
        retrieval=torch.zeros(1,device=x.device)
        y,_=m(x,q,target,retrieval,cache=self)
        self.pos=x.shape[1]
        return y

    def prefill_chunk(self,m,x):
        """Causal streaming prefix continuation, including incomplete groups."""
        if m.training or x.shape[0]!=1 or not 0<x.shape[1]<=HYBRID_PREFILL_TOKENS or self.pos+x.shape[1]>self.capacity:
            raise ValueError("invalid attention prefill chunk")
        if x.shape[1]<=self.window:
            return self.forward(m,x)
        return torch.cat([self.forward(m,piece) for piece in x.split(self.window,dim=1)],1)

    def forward(self,m,x):
        c,z=m.core,m.core.config; b,t,_=x.shape
        assert b==1 and 0<t<=self.window and self.pos+t<=self.capacity
        p=torch.arange(self.pos,self.pos+t,device=x.device)
        qr=c.q_a_norm(canonical_index_projection(c.q_a_proj,x) if self.csa is not None else c.q_a_proj(x)); q=c.q_b_proj(qr).reshape(b,t,z.num_attention_heads,z.head_dim)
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
            self.index.append(canonical_index_projection(c.index_kv_proj,x,fp32=True),canonical_index_projection(c.index_gate_proj,x,fp32=True),c.index_position_bias,c.index_kv_norm,m.rope)
            assert self.csa.count==self.index.count==(self.pos+t)//z.csa_compress_rate
        if self.hca is not None:
            kv,gate,bias,norm=m.hca_parameters()
            self.hca.append(compression_project(kv,x),compression_project(gate,x),bias,norm,m.rope)
            assert self.hca.count==(self.pos+t)//z.hca_compress_rate
        selected,valid=self.select_csa(m,x,qr,p)
        lm=None if keypos is None else ((keypos[None,:]<=p[:,None])&(keypos[None,:]>p[:,None]-self.window))[None,:,None,:]
        y=paged_attention_values(q,keys,selected,self.hca,p,lm,valid[:,:,None,:],c.sinks,c.scale)
        y=attention_output(m,y,p)
        if not decode: self.local.index_copy_(1,p%self.window,local)
        self.pos+=t
        return y


    def select_csa(self,m,x,qr,p,score_fn=page_index_scores):
        c,z=m.core,m.core.config
        if self.csa is None:
            return self.local[:,None,:0].expand(1,p.numel(),0,z.head_dim),torch.zeros((1,p.numel(),0),device=p.device,dtype=torch.bool)
        assert self.index is not None
        if self.index.count>z.index_topk:
            iq=m.rope(canonical_index_projection(c.index_q_proj,qr).reshape(1,p.numel(),z.index_n_heads,z.index_head_dim),p)
            iw=canonical_index_projection(c.index_weight_proj,x).float()*z.index_n_heads**-0.5
        else:
            # All completed rows fit: index projections cannot affect selection.
            iq=iw=x.new_empty((0,))
        return paged_csa_selection(self.csa,self.index,iq,iw,p,z.index_topk,score_fn)

    def static_features(self,m,x,p,emit_csa,emit_hca):
        """Fixed-shape graph: only local ring and pending compressors."""
        c,z=m.core,m.core.config
        qr=c.q_a_norm(canonical_index_projection(c.q_a_proj,x) if self.csa is not None else c.q_a_proj(x)); q=c.q_b_proj(qr).reshape(1,1,z.num_attention_heads,z.head_dim)
        if z.normalize_query_output: q=c.q_b_norm(q)
        q=m.rope(q,p); local=m.rope(c.kv_norm(c.kv_proj(x)),p)
        self.local.index_copy_(1,p%self.window,local)
        cs=ix=hs=None
        if self.csa is not None:
            assert self.index is not None
            cs=self.csa.static_append(compression_project(c.compressor_kv_proj,x),compression_project(c.compressor_gate_proj,x),c.compressor_position_bias,c.compressor_kv_norm,m.rope,p,emit_csa)
            ix=self.index.static_append(canonical_index_projection(c.index_kv_proj,x,fp32=True),canonical_index_projection(c.index_gate_proj,x,fp32=True),c.index_position_bias,c.index_kv_norm,m.rope,p,emit_csa)
        if self.hca is not None:
            kv,gate,bias,norm=m.hca_parameters()
            hs=self.hca.static_append(compression_project(kv,x),compression_project(gate,x),bias,norm,m.rope,p,emit_hca)
        slots=chronological_ring_positions(p,self.window,x.device)
        keys=self.local.index_select(1,slots)
        return qr,q,keys,cs,ix,hs

    def static_decode(self,m,x,p,emit_csa,emit_hca,kernels=None):
        """Host schedules resident pages; all compiled kernels are tensor-only."""
        if self.pos>=self.capacity:
            raise ValueError("attention capacity exceeded")
        c=m.core
        features=AttentionCache.static_features if kernels is None else kernels.features
        qr,q,keys,cs,ix,hs=features(self,m,x,p,emit_csa,emit_hca)
        for comp,row in ((self.csa,cs),(self.index,ix),(self.hca,hs)):
            if comp is not None:
                comp.commit_static(row,self.pos+1)
        selected,valid=self.select_csa(m,x,qr,p,page_index_scores if kernels is None else kernels.index_scores)
        lm=torch.arange(self.window,device=x.device)<(p+1).clamp(max=self.window)
        y=paged_attention_values(q,keys,selected,self.hca,p,lm,valid[:,:,None,:],c.sinks,c.scale,
            page_attention_scores if kernels is None else kernels.scores,page_attention_sum if kernels is None else kernels.value_sum)
        y=(attention_output if kernels is None else kernels.output)(m,y,p)
        self.pos+=1
        return y

    def decode(self,m,x,compiled=None):
        if self.pos>=self.capacity: raise ValueError('attention capacity exceeded')
        p=torch.tensor([self.pos],device=x.device,dtype=torch.long)
        ec,eh=self.emits()
        return self.static_decode(m,x,p,ec,eh,compiled)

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
               or comp.bank.used!=comp.count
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


def attention_page_workspace_budget(model, capacity, dtype, attention_layers, query_tokens=1):
    """Bound tensor workspace by query tile, window, top-k and page geometry.

    Independent of history length after top-k/page saturation. Full-prefix
    reference and backend allocator/compilation work are admitted separately.
    """
    size=torch.empty((),dtype=dtype).element_size()
    work=0
    for b in model.blocks:
        if b.i not in attention_layers:
            continue
        z=b.mixer.core.config
        k=min(z.index_topk,capacity//z.csa_compress_rate) if b.mixer.mode!='hca' else 0
        h=capacity//z.hca_compress_rate if b.mixer.mode!='csa' else 0
        page=SUMMARY_PAGE_ROWS if k or h else 0
        q=min(query_tokens,capacity,z.sliding_window)
        local=z.sliding_window+q-1
        # Bounded index logits/candidate vectors, score/probability tiles,
        # FP32 normalizer and compensated values. Include raw projection
        # and open-compressor workspace in addition to page contractions.
        width=z.head_dim+z.index_head_dim
        compress=16*(q+max(z.csa_compress_rate,z.hca_compress_rate))*width
        work=max(work,q*(8*page*z.index_n_heads+4*(k+page)*(z.head_dim*size+32)
                 +16*z.num_attention_heads*(local+k+page+1)
                 +8*(local+k)*z.head_dim
                 +32*z.num_attention_heads*z.head_dim)
                 +8*page*max(z.head_dim,z.index_head_dim)+compress)
    return work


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
        self.attention_decode=functools.partial(dense_attention_decode,kernels=PagedAttentionKernels(compile_backend)) if static_decode and compile_backend is not None else None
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
            workspace=attention_page_workspace_budget(model,alloc_capacity,dtype,self.attention_layers)
            if expected+workspace > free: raise MemoryError(f'cache and decode workspace need {expected+workspace} bytes; free VRAM {free}')
        for b in model.blocks:
            if b.i in self.attention_layers:
                if alloc_capacity>b.mixer.core.config.max_position_embeddings: raise ValueError('capacity exceeds architecture')
                self.states[b.i]=AttentionCache(b.mixer,alloc_capacity,device,dtype)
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
        prefilling=self.pos==0
        packed=getattr(self.model,"packed_int8",False)
        # Quantized CPU projections/MLP can have input-dependent scales.
        # Preserve their established layer-major prompt geometry.
        tile=len(ids) if packed or not prefilling else HYBRID_PREFILL_TOKENS
        observed: dict[int,tuple[object,list[torch.Tensor],list[torch.Tensor]]]={}
        def collect(block,residual,output):
            if block.i not in observed:
                observed[block.i]=(block,[],[])
            # Full-prefix observations are diagnostic only. For multiple
            # tiles, retain them on host rather than pinning every layer's
            # activations on the accelerator.
            if len(ids)>tile:
                residual=residual.detach().to('cpu',copy=True)
                output=output.detach().to('cpu',copy=True)
            observed[block.i][1].append(residual)
            observed[block.i][2].append(output)
        try:
            with eager_scope(self.device,self.deferred_fusion), precision_scope(self.device), torch.autocast(device_type=self.device.type,dtype=self.dtype,enabled=self.device.type in ('cuda','tpu')):
                for start in range(0,len(ids),tile):
                    piece=ids[start:start+tile]
                    x=self._run_tile(piece,prefilling,collect if observer is not None else None,check_finite)
                    self.pos+=len(piece)
                    self.check_storage()
                # Only the final prefix token needs vocabulary logits.
                hidden=rms_norm_fp32(x[:,-1].to(self.dtype),self.model.final_norm,eps=1e-5)
                logits=(self.model.head_int8(hidden) if packed else F.linear(hidden,self.model.head)).float().squeeze(0)
                if observer is not None:
                    for block,inputs,outputs in observed.values():
                        observed_input=(inputs[0] if len(inputs)==1 else torch.cat(inputs,1)).to(self.device)
                        observed_output=(outputs[0] if len(outputs)==1 else torch.cat(outputs,1)).to(self.device)
                        observer(block,observed_input,observed_output)
                        inputs.clear(); outputs.clear()
            if check_finite and not torch.isfinite(logits).all().item(): raise FloatingPointError('nonfinite logits')
            if self.trace: self.trace('cache.advance',position=self.pos,bytes=self.bytes(),max_bytes=self.allocated_bytes)
            return logits
        except BaseException:
            self.close(); raise

    def _run_tile(self,ids,prefilling,observer,check_finite):
        """Advance all causal layers over one prefix tile, retaining their states."""
        tokens=torch.tensor([ids],device=self.device,dtype=torch.long)
        packed=getattr(self.model,"packed_int8",False)
        x=(self.model.embedding_int8(tokens) if packed else F.embedding(tokens,self.model.embedding)).float()
        for b in self.model.blocks:
            if self.trace: self.trace('layer.start',layer=b.i,pos=self.pos,tokens=len(ids))
            state=self.states[b.i]
            if observer is not None: residual=x
            if b.i not in self.attention_layers and not prefilling and not packed:
                assert self.mamba_decode is not None
                x=self.mamba_decode(b,x,state,self.mamba_steps[b.i],self.dtype)
                if observer is not None: observer(b,residual,x)
                if self.trace:
                    if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                    self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                continue
            if b.i in self.attention_layers and self.static_decode and not prefilling and self.attention_decode is not None:
                p=torch.tensor([state.pos],device=self.device,dtype=torch.long)
                ec,eh=state.emits()
                if state.pos!=self.pos or state.pos>=state.capacity: raise RuntimeError('attention position contract violated')
                with precision_scope(self.device,self.attention_precision):
                    x=self.attention_decode(b,x,state,p,ec,eh,self.dtype)
                if observer is not None: observer(b,residual,x)
                if self.trace:
                    if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                    self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
                continue
            if b.i not in self.attention_layers and prefilling and self.mamba_prefill_tile is not None:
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
                    if prefilling:
                        y=(torch.cat([state.forward(b.mixer,piece) for piece in norm.split(min(HYBRID_PREFILL_TOKENS,state.window),dim=1)],1)
                           if packed else state.prefill_chunk(b.mixer,norm))
                    elif self.static_decode:
                        y=state.decode(b.mixer,norm)
                    else:
                        y=state.forward(b.mixer,norm)
            else:
                with torch.autocast(device_type=self.device.type,enabled=False):
                    if not prefilling:
                        y,nxt=recurrent_step(b.mixer,norm,state)
                        store_recurrent_state(state,nxt)
                    else:
                        y=prefill_recurrent(b.mixer,norm,state,self.parallel_prefill,self.prefill_tile_tokens,self.ssd_chunk_tokens)
            x=residual_mlp(b,x+y.float(),self.dtype,packed)
            if observer is not None: observer(b,residual,x)
            if self.trace:
                if check_finite and not torch.isfinite(x).all().item(): raise FloatingPointError(f'nonfinite block {b.i}')
                self.trace('layer.ok',layer=b.i,pos=self.pos,tokens=len(ids))
        return x
