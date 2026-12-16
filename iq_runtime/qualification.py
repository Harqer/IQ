"""Same-input production prefill and decode qualification without mutating a live session."""
import copy
import torch
from .cache import dense_mamba_decode, dense_attention_decode, dense_mamba_prefill_features, dense_mamba_prefill_projection, prefill_mamba_block, residual_mlp, fixed_ssd_chunk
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
def verify_mamba_rank_precision(device,backend,deferred):
    """Reproduce the captured rank-product regression before checkpoint recovery."""
    from .backend import compile_inference_graph
    from .model import mimo_rank_contract
    from iq_model.state.mamba3_cpu import materialize_mimo_rank
    # Identical rank geometry to the six-token Block 23 capture.
    gated=torch.tensor([-18.516828536987305,-13.424567222595215,
                        -20.030237197875977,-8.875711441040039],dtype=torch.float32,device="cpu").reshape(1,1,4,1,1).expand(1,6,4,64,64).contiguous()
    weight=torch.tensor([.0859375,.1103515625,.01397705078125,.201171875],dtype=torch.float32,device="cpu").reshape(4,1,1).expand(4,64,64).contiguous()
    expected=(gated.double()*weight.double()).sum(2).float().bfloat16()
    with eager_scope(device,deferred),precision_scope(device),torch.autocast(device_type=device.type,enabled=False):
        g,w=gated.to(device),weight.to(device)
        compiled=compile_inference_graph(mimo_rank_contract,backend)
        for label,fn in [('compiled',compiled),('eager',mimo_rank_contract)]:
            features=fn(g,w)
            if features.dtype!=torch.float32:
                raise RuntimeError(label+' rank precision contract returned non-FP32')
            if label=='eager':
                materialize_mimo_rank(features)
            torch.testing.assert_close(features.bfloat16().cpu(),expected,atol=0,rtol=0,
                                       msg=label+' premature BF16 rank-product rounding')
    return True


@torch.inference_mode()
def verify_mamba_prefill_graph(device,dtype,policy,atol,rtol):
    """Exercise the real compiled prefill entry points before checkpoint download."""
    from types import SimpleNamespace
    from torch import nn
    from .cache import IQSession
    from .model import parallel_chunk,parallel_prefill
    from iq_model.state.mamba3_cpu import CPUConfig,CPUMamba3State,Mamba3CPU
    verify_mamba_rank_precision(device,policy['mamba_prefill_compile_backend'],policy['deferred_fusion'])
    cfg=CPUConfig(32,1,d_state=16,headdim=16)
    tile=policy['prefill_tile_tokens']; chunk=policy['ssd_chunk_tokens']
    length=tile+max(1,tile-2)
    generator=torch.Generator(device='cpu').manual_seed(71)
    def weight(*shape): return (torch.randn(*shape,generator=generator)*.1).to(dtype)
    with torch.random.fork_rng(devices=[]):
        block=nn.Module(); block.i=1
        block.mixer=Mamba3CPU(cfg,dtype=dtype,device='cpu')
        block.mixer.core.in_proj.weight.copy_(weight(*block.mixer.core.in_proj.weight.shape))
        block.mixer.core.out_proj.weight.copy_(weight(*block.mixer.core.out_proj.weight.shape))
        for name,value in [('norm_weight',torch.ones(32,dtype=dtype)),('norm2_weight',torch.ones(32,dtype=dtype)),
                           ('mlp_fc1_weight',weight(64,32)),('mlp_fc2_weight',weight(32,32))]:
            block.register_buffer(name,value)
        block.to(device).eval()
    model=SimpleNamespace(blocks=[block],embedding=weight(length+2,32).to(device),
                          head=weight(length+2,32).to(device),final_norm=torch.ones(32,device=device,dtype=dtype))
    def new(backend):
        return IQSession(model,length+1,device,dtype,parallel_prefill,CPUMamba3State,[],
                         mamba_prefill_compile_backend=backend,ssd_chunk_fn=parallel_chunk,
                         prefill_tile_tokens=tile,ssd_chunk_tokens=chunk,deferred_fusion=policy['deferred_fusion'])
    compiled=new(policy['mamba_prefill_compile_backend']); eager=new(None)
    try:
        ids=list(range(1,length+1))
        actual=compiled.run(ids).cpu(); expected=eager.run(ids).cpu()
        torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
        for name in ('angle','ssm','k','v'):
            a=getattr(compiled.states[1],name).cpu(); b=getattr(eager.states[1],name).cpu()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise FloatingPointError('nonfinite prefill startup state: '+name)
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
        if compiled.pos!=length or compiled.states[1].ssm.dtype!=torch.float32 or compiled.states[1].angle.dtype!=torch.float32:
            raise RuntimeError('compiled Mamba prefill startup state contract failed')
        return {'tile_tokens':tile,'ssd_chunk_tokens':chunk,'prompt_tokens':length,'state':'fp32','parity':True}
    finally:
        compiled.close();eager.close()


@torch.inference_mode()
def compare_mamba_prefill_modes(session,block,residual,observed,query,target,retrieval,check):
    """Compare the actual compiled tile, same-geometry eager tile, and full-prefix oracle.

    Do not attach hooks inside a full-graph executable. Strict eager is diagnostic
    only; each output materializes before changing execution mode.
    """
    device,dtype=session.device,session.dtype
    residual=residual.to(device)
    label=f'prefill_modes_block_{block.i}'
    if session.mamba_prefill_tile is None:
        raise ValueError('mode comparison requires compiled Mamba prefill')
    def run(route,deferred):
        with eager_scope(device,deferred),precision_scope(device),torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type in ('cuda','tpu')):
            if route=='reference':
                output,_=block(residual,query,target,retrieval)
            else:
                state=session.state_type.create(residual.shape[0],block.mixer.config,device=device,kv_dtype=dtype)
                tile,project,mlp=(session.mamba_prefill_tile,session.mamba_prefill_projection,session.mamba_prefill_mlp) if route=='compiled' else (dense_mamba_prefill_features,dense_mamba_prefill_projection,residual_mlp)
                output=prefill_mamba_block(block,residual,state,session.mamba_prefill_features,tile,project,mlp,
                                           session.prefill_tile_tokens,session.ssd_chunk_tokens,dtype)
            return output.cpu()
    results={}
    for deferred,mode in ((True,'fused'),(False,'strict')):
        for route in ('reference','compiled','eager_cache'):
            results[mode,route]=run(route,deferred)
        ref=results[mode,'reference']; compiled=results[mode,'compiled']; eager=results[mode,'eager_cache']
        check(label+'_'+mode+'_compiled_vs_reference',compiled,ref)
        check(label+'_'+mode+'_eager_cache_vs_reference',eager,ref)
        check(label+'_'+mode+'_compiled_vs_eager_cache',compiled,eager)
    for route in ('reference','compiled','eager_cache'):
        check(label+'_'+route+'_fused_vs_strict',results['fused',route],results['strict',route])
    check(label+'_isolated_vs_observed',results['fused' if session.deferred_fusion else 'strict','compiled'],observed.cpu())
