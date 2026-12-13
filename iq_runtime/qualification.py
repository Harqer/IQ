"""Same-input production prefill and decode qualification without mutating a live session."""
import copy
import torch
from .cache import dense_mamba_decode, dense_attention_decode, residual_mlp, fixed_ssd_chunk, prefill_recurrent
from .backend import eager_scope, precision_scope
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


@torch.inference_mode()
def compare_mamba_prefill_modes(session,block,residual,observed,query,target,retrieval,eager_prefill,check):
    """Localize a failed block on identical materialized inputs, not a new token trajectory.

    Strict eager is diagnostic only. Each variant completes before switching
    modes. Projection hooks are a separate replay because retaining tensors
    can itself change TorchTPU's deferred graph partitioning.
    """
    device,dtype=session.device,session.dtype
    residual=residual.to(device)
    label=f'prefill_modes_block_{block.i}'
    def run(route,deferred,probe=False):
        captures={}; handles=[]
        if probe:
            def capture(name):
                def hook(module,args,out):
                    captures.setdefault(name,[]).append((args[0],out))
                return hook
            for name in ('in_proj','out_proj'):
                handles.append(getattr(block.mixer.core,name).register_forward_hook(capture(name)))
        try:
            with eager_scope(device,deferred),precision_scope(device),torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type in ('cuda','tpu')):
                if route=='reference':
                    output,_=block(residual,query,target,retrieval)
                else:
                    state=session.state_type.create(residual.shape[0],block.mixer.config,device=device,kv_dtype=dtype)
                    norm=F.rms_norm(residual.to(dtype),(residual.shape[-1],),block.norm_weight,eps=1e-5)
                    with torch.autocast(device_type=device.type,enabled=False):
                        prefill=session.parallel_prefill if route=='compiled' else eager_prefill
                        y=prefill_recurrent(block.mixer,norm,state,prefill,session.prefill_tile_tokens,session.ssd_chunk_tokens)
                    output=residual_mlp(block,residual+y.float(),dtype)
                output=output.cpu()
                captures={name:[(x.cpu(),y.cpu()) for x,y in values] for name,values in captures.items()}
            return output,captures
        finally:
            for handle in handles: handle.remove()
    results={}
    for deferred,mode in ((True,'fused'),(False,'strict')):
        for route in ('reference','compiled','eager_cache'):
            results[mode,route]=run(route,deferred)[0]
        ref=results[mode,'reference']; compiled=results[mode,'compiled']; eager=results[mode,'eager_cache']
        check(label+'_'+mode+'_compiled_vs_reference',compiled,ref)
        check(label+'_'+mode+'_eager_cache_vs_reference',eager,ref)
        check(label+'_'+mode+'_compiled_vs_eager_cache',compiled,eager)
    for route in ('reference','compiled','eager_cache'):
        check(label+'_'+route+'_fused_vs_strict',results['fused',route],results['strict',route])
    check(label+'_isolated_vs_observed',results['fused' if session.deferred_fusion else 'strict','compiled'],observed.cpu())
    # Examine projection boundaries only for modes that reproduce the error.
    for deferred,mode in ((True,'fused'),(False,'strict')):
        if torch.equal(results[mode,'compiled'],results[mode,'reference']): continue
        a,ap=run('compiled',deferred,True); b,bp=run('reference',deferred,True)
        check(label+'_'+mode+'_instrumented_compiled_vs_unobserved',a,results[mode,'compiled'])
        check(label+'_'+mode+'_instrumented_reference_vs_unobserved',b,results[mode,'reference'])
        for name in ('in_proj','out_proj'):
            if len(ap[name])!=len(bp[name]): raise RuntimeError('Projection tile count changed: '+name)
            for i,((ax,ay),(bx,by)) in enumerate(zip(ap[name],bp[name])):
                check(f'{label}_{mode}_{name}_{i}_input',ax,bx)
                check(f'{label}_{mode}_{name}_{i}_output',ay,by)
