"""Same-input production prefill and decode qualification without mutating a live session."""
import copy
import torch
from .cache import dense_mamba_decode, dense_attention_decode, residual_mlp, fixed_ssd_chunk
from torch.nn import functional as F


def _clone_cache(state):
    clone=copy.copy(state)
    clone.local=state.local.clone()
    for name in ('csa','index','hca'):
        src=getattr(state,name); dst=copy.copy(src)
        for key,tensor in vars(src).items():
            if torch.is_tensor(tensor): setattr(dst,key,tensor.clone())
        setattr(clone,name,dst)
    return clone


def _compare_cache_tensor(label,a,b,check):
    # Negative infinity is an intentional empty-gate sentinel, not a numerical result.
    mask=torch.isneginf(a)
    if not torch.equal(mask,torch.isneginf(b)):
        raise AssertionError(label+' sentinel mismatch')
    check(label,a.masked_fill(mask,0),b.masked_fill(mask,0))


def qualify_decode_block(session,block,residual,check):
    """Use identical real cache contents and reference-token input on both paths."""
    state=session.states[block.i]; label=f'production_block_{block.i}'
    if block.i not in session.attention_layers:
        a,b=state.clone_state(),state.clone_state()
        step=session.mamba_steps[block.i]
        eager=dense_mamba_decode(block,residual,a,step,session.dtype)
        production=session.mamba_decode(block,residual,b,step,session.dtype)
        check(label+'_output',production,eager)
        for key in ('angle','ssm','k','v'):
            check(label+'_'+key,getattr(b,key),getattr(a,key))
    else:
        a,b=_clone_cache(state),_clone_cache(state)
        if session.static_decode:
            p=torch.tensor([state.pos],device=session.device,dtype=torch.long)
            ec=(state.pos+1)%state.csa.rate==0; eh=(state.pos+1)%state.hca.rate==0
            eager=dense_attention_decode(block,residual,a,p,ec,eh,session.dtype)
            production=(session.attention_decode or dense_attention_decode)(block,residual,b,p,ec,eh,session.dtype)
            a.advance(); b.advance()
        else:
            # Non-static production uses the canonical dynamic cache path.
            norm=F.rms_norm(residual.to(session.dtype),(residual.shape[-1],),block.norm_weight,eps=1e-5)
            eager=residual_mlp(block,residual+a.forward(block.mixer,norm).float(),session.dtype)
            production=residual_mlp(block,residual+b.forward(block.mixer,norm).float(),session.dtype)
        check(label+'_output',production,eager)
        check(label+'_local',b.local,a.local)
        for name in ('csa','index','hca'):
            ca,cb=getattr(a,name),getattr(b,name)
            for key,tensor in vars(ca).items():
                if torch.is_tensor(tensor):
                    _compare_cache_tensor(label+'_'+name+'_'+key,getattr(cb,key),tensor,check)
    return production


def compare_ssd_paths(label, actual, args, eager_chunk, tile_size, check):
    """Isolate compiler and padding effects using the real production SSD operands."""
    padded=fixed_ssd_chunk(eager_chunk,tile_size,*args)
    unpadded=eager_chunk(*args)
    for i,name in enumerate(('output','state')):
        check(label+'_compiled_vs_padded_eager_'+name,actual[i],padded[i])
        check(label+'_padded_vs_unpadded_eager_'+name,padded[i],unpadded[i])
