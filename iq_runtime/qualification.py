"""Same-input production prefill and decode qualification without mutating a live session."""
import copy
import torch
from .cache import dense_mamba_decode, dense_attention_decode, dense_mamba_prefill_features, dense_mamba_prefill_projection, prefill_mamba_block, residual_mlp, fixed_ssd_chunk, HYBRID_PREFILL_TOKENS
from .backend import eager_scope, precision_scope
from iq_model.state.rotary_phase import phase_difference
from iq_model.norm import rms_norm_fp32


def _clone_cache(state):
    clone=copy.copy(state)
    clone.local=state.local.clone()
    for name,src in state.compressors():
        dst=copy.copy(src)
        dst.bank=copy.copy(src.bank)
        dst.bank.pages=[page.clone() for page in src.bank.pages]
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
        delta=phase_difference(b.angle,b.angle_low,a.angle,a.angle_low)
        check(label+'_angle',delta,torch.zeros_like(delta))
        for key in ('ssm','ssm_low','k','v'):
            check(label+'_'+key,getattr(b,key),getattr(a,key))
    else:
        a,b=_clone_cache(state),_clone_cache(state)
        if session.static_decode:
            p=torch.tensor([state.pos],device=session.device,dtype=torch.long)
            ec,eh=state.emits()
            eager=dense_attention_decode(block,residual,a,p,ec,eh,session.dtype)
            production=(session.attention_decode or dense_attention_decode)(block,residual,b,p,ec,eh,session.dtype)
        else:
            # Non-static production uses the canonical dynamic cache path.
            norm=rms_norm_fp32(residual.to(session.dtype),block.norm_weight,eps=1e-5)
            eager=residual_mlp(block,residual+a.forward(block.mixer,norm).float(),session.dtype)
            production=residual_mlp(block,residual+b.forward(block.mixer,norm).float(),session.dtype)
        check(label+'_output',production,eager)
        check(label+'_local',b.local,a.local)
        for name,ca in a.compressors():
            cb=getattr(b,name)
            if ca.count!=cb.count or ca.bank.used!=cb.bank.used or len(ca.bank.pages)!=len(cb.bank.pages):
                raise AssertionError(label+'_'+name+' page boundary mismatch')
            for n,(ap,bp) in enumerate(zip(ca.bank.pages,cb.bank.pages,strict=True)):
                _compare_cache_tensor(label+'_'+name+'_page_'+str(n),bp,ap,check)
            for key,tensor in vars(ca).items():
                if torch.is_tensor(tensor):
                    _compare_cache_tensor(label+'_'+name+'_'+key,getattr(cb,key),tensor,check)
    return production


def compare_ssd_paths(label, actual, args, eager_chunk, tile_size, check):
    """Isolate compiler and padding effects using the real production SSD operands."""
    padded=fixed_ssd_chunk(eager_chunk,tile_size,*args)
    unpadded=eager_chunk(*args)
    for i,name in enumerate(('output','state','state_low') if len(actual)==3 else ('output','state')):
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


def mamba_bc_norm_fixture(dtype):
    """Captured Block 13 B/C operands, shared by qualification and diagnostics."""
    row = torch.tensor([
        -0.23046875, 0.07763671875, -0.5703125, -1.3359375, -1.6640625, -1.0390625, -1.7265625, -1.984375,
        -0.28125, -0.041259765625, -1.765625, -1.671875, -1.265625, -1.6484375, 0.7421875, -0.5859375,
        -0.98046875, -0.431640625, -0.7890625, -0.55078125, -1.1796875, -0.56640625, -0.56640625, -1.796875,
        -1.5546875, -1.2109375, -0.75, -1.9921875, -1.6640625, -0.90625, -0.84375, -0.90234375,
        -1.5390625, -2.359375, -0.302734375, -1.03125, 0.076171875, -1.125, -1.7890625, -0.01495361328125,
        -0.58984375, -2.078125, -3.8125, -0.80078125, -1.1953125, -0.98828125, -1.0, -0.5859375,
        -0.70703125, 1.3828125, -0.490234375, -1.390625, -1.515625, -1.875, -1.796875, -1.3046875,
        0.197265625, -1.3359375, -0.8359375, -1.2890625, -0.126953125, -1.125, -1.3515625, -1.703125,
        -0.953125, -2.3125, -0.66015625, -0.55859375, -0.03759765625, -0.9921875, -0.921875, -0.466796875,
        -0.50390625, -2.296875, -0.65234375, -0.328125, -0.431640625, 0.15625, -0.5390625, -0.90234375,
        -1.125, -1.0390625, 0.162109375, -0.984375, -0.1396484375, -0.455078125, 0.059814453125, -1.15625,
        0.578125, -1.6015625, -0.5234375, -1.703125, 0.73828125, -1.203125, -1.609375, -0.2392578125,
        -0.9140625, -1.125, -1.8125, -0.369140625, -1.09375, -0.65625, -1.3359375, 1.03125,
        -0.25390625, -1.3359375, -2.3125, -0.58203125, -1.390625, -1.6328125, -0.95703125, -1.9375,
        -0.255859375, -0.8203125, -0.279296875, -0.703125, -0.236328125, -1.4453125, -1.46875, -1.8359375,
        -2.8125, -0.23046875, -1.296875, -0.51171875, -0.328125, -0.75390625, -0.64453125, -0.8046875,
    ], dtype=dtype, device="cpu")
    x = row.reshape(1,1,1,1,128).expand(1,6,4,1,128).contiguous()
    weight = torch.ones(128, dtype=dtype, device="cpu")
    weight[119] = 0.96484375
    return x, weight


@torch.inference_mode()
def verify_mamba_bc_norm(device, dtype, backend, deferred):
    """Captured BF16 rounding-midpoint check before model recovery.

    Use the sensitive 128-channel input from Block 13 with a synthetic
    scale vector except for lane 119; retain the original rank/tile geometry.
    Run the real shared B/C module, independently rounded on CPU in FP64.
    """
    from iq_model.state.mamba3_cpu import _RMSNormCPU
    from .backend import compile_inference_graph

    x, weight = mamba_bc_norm_fixture(dtype)
    xd = x.double()
    expected = (xd * weight.double() / (xd.square().mean(-1,keepdim=True)+1e-5).sqrt()).to(dtype)
    if dtype == torch.bfloat16 and expected[0,0,2,0,119].item() != -1.4609375:
        raise RuntimeError("BF16 midpoint fixture changed")
    module = _RMSNormCPU(128, eps=1e-5, device="cpu", dtype=dtype)
    module.weight.copy_(weight)
    module = module.to(device).eval()
    inp = x.to(device)
    paths = [('eager', module)]
    if backend is not None:
        paths.append(('compiled', compile_inference_graph(module,backend)))
    with eager_scope(device,deferred), precision_scope(device), torch.autocast(device_type=device.type,enabled=False):
        for label, fn in paths:
            actual = fn(inp).cpu()
            if actual.dtype != dtype:
                raise RuntimeError(label + " B/C RMSNorm output dtype changed")
            torch.testing.assert_close(actual,expected,atol=0,rtol=0,
                                       msg=label+" B/C RMSNorm midpoint rounding")
    return {"dtype": str(dtype), "elements": x.numel(), "eager": True,
            "compiled": backend is not None, "parity": True}


@torch.inference_mode()
def verify_residual_rms_norm(device, dtype, backend, deferred):
    """Exercise the captured Block 5 rounding boundary before model recovery."""
    import json
    from pathlib import Path
    from .backend import compile_inference_graph

    fixture = json.loads((Path(__file__).parent / "fixtures/residual_rms_norm_block5.json").read_text())
    row = torch.tensor(fixture["row"], dtype=dtype, device="cpu")
    if row.numel() != 2048:
        raise RuntimeError("Residual RMSNorm fixture has an unexpected width")
    # Original six-token shape; only the three offending scale entries are needed.
    inp = row.reshape(1, 1, 2048).expand(1, 6, 2048).contiguous()
    weight = torch.zeros(2048, dtype=dtype, device="cpu")
    for lane, scale in fixture["lanes"].items():
        weight[int(lane)] = scale
    xd = inp.double()
    expected = (xd * weight.double() / (xd.square().mean(-1, keepdim=True) + 1e-5).sqrt()).to(dtype)
    if dtype == torch.bfloat16:
        assert expected[0, 1, [346, 425, 1515]].tolist() == [
            -0.2001953125, -0.0250244140625, -0.0250244140625
        ], "Residual RMSNorm midpoint fixture changed"
    paths = [("eager", rms_norm_fp32)]
    if backend is not None:
        paths.append(("compiled", compile_inference_graph(rms_norm_fp32, backend)))
    with eager_scope(device, deferred), precision_scope(device), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
        x, w = inp.to(device), weight.to(device)
        for label, fn in paths:
            actual = fn(x, w, eps=1e-5).cpu()
            if actual.dtype != dtype:
                raise RuntimeError(label + " residual RMSNorm output dtype changed")
            torch.testing.assert_close(actual, expected, atol=0, rtol=0,
                                       msg=label + " residual RMSNorm midpoint rounding")
    return {"dtype": str(dtype), "elements": inp.numel(), "eager": True,
            "compiled": backend is not None, "parity": True}


@torch.inference_mode()
def verify_ssd_state_arithmetic(device,dtype,backend,deferred):
    """One packed cancellation/underflow gate before recovering any weights."""
    from .backend import compile_inference_graph
    from .model import parallel_chunk

    # Separate heads exercise the exact-cancellation case and the scaled
    # decay case in one invocation of the same production SSD kernel.
    q=torch.ones(1,4,4,3,2,dtype=dtype,device='cpu')
    q[:,:,:,1:,1]=0
    k=torch.zeros_like(q)
    k[:,0,0,0,0]=-4096.
    v=torch.ones(1,4,3,1,dtype=dtype,device='cpu')
    initial=torch.tensor([[[[float(2**24),1.]],[[2.0**100,0.]],[[2.0**100,0.]]]],dtype=torch.float32,device='cpu')
    log_a=torch.zeros(1,4,3,dtype=torch.float32,device='cpu')
    log_a[:,2:,1]=-60.
    log_a[:,0,2]=-110.
    beta=torch.zeros_like(log_a)
    gamma=torch.zeros_like(log_a)
    gamma[:,0,0]=4096.
    rank=torch.zeros(3,4,1,dtype=torch.float32,device='cpu')
    rank[:,0]=1.
    args=(q,k,v,torch.zeros_like(k[:,0]),torch.zeros_like(v[:,0]),initial,log_a,beta,gamma,rank)
    expected_decay=(2.0**100*log_a[0,:,1:].double().cumsum(0).exp()).float()
    expected_out=torch.ones(1,4,4,3,1,dtype=torch.float32,device='cpu')
    expected_out[0,:,:,1:,0]=expected_decay[:,None,:]
    expected_state=torch.tensor([[[[0.,1.]],[[expected_decay[-1,0].item(),0.]],[[expected_decay[-1,1].item(),0.]]]],dtype=torch.float32,device='cpu')
    paths=[('eager',parallel_chunk)]
    if backend is not None:
        paths.append(('compiled',compile_inference_graph(parallel_chunk,backend)))
    with eager_scope(device,deferred),precision_scope(device),torch.autocast(device_type=device.type,enabled=False):
        operands=tuple(x.to(device) for x in args)
        for label,fn in paths:
            out,state=fn(*operands)
            out,state=out.cpu(),state.cpu()
            torch.testing.assert_close(out[:,:,:,0],expected_out[:,:,:,0],atol=0,rtol=0,msg=label+' SSD cancellation readout')
            torch.testing.assert_close(state[:,0],expected_state[:,0],atol=0,rtol=0,msg=label+' SSD cancellation state')
            torch.testing.assert_close(out[:,:,:,1:],expected_out[:,:,:,1:],atol=0,rtol=1e-5,msg=label+' SSD composed and leaf decay readout')
            torch.testing.assert_close(state[:,1:],expected_state[:,1:],atol=0,rtol=1e-5,msg=label+' SSD composed and leaf decay state')
            # Exact binary32 adversary: half-ULP residual survives a
            # cache boundary and is then exposed by cancellation.
            qb=torch.ones_like(operands[0]); kb=torch.zeros_like(qb)
            kb[:,1,0]=2.0**-9; kb[:,2,0]=-4096.
            vb=torch.ones_like(operands[2]); zero=torch.zeros_like(operands[6])
            gb=torch.ones_like(zero); gb[:,2]=8.
            start=torch.full_like(operands[5],32768.)
            low=torch.zeros_like(start); mx=operands[-1]
            _,hi,lo=fixed_ssd_chunk(fn,4,qb[:,:2],kb[:,:2],vb[:,:2],
                                   operands[3],operands[4],start,zero[:,:2],zero[:,:2],gb[:,:2],mx,low)
            _,final,tail=fixed_ssd_chunk(fn,4,qb[:,2:],kb[:,2:],vb[:,2:],
                                         kb[:,1].clone(),vb[:,1].clone(),hi,zero[:,2:],zero[:,2:],gb[:,2:],mx,lo)
            torch.testing.assert_close(final.cpu(),torch.full_like(expected_state,2.0**-9),
                                       atol=0,rtol=0,msg=label+' SSD persisted residual')
            torch.testing.assert_close(tail.cpu(),torch.zeros_like(expected_state),
                                       atol=0,rtol=0,msg=label+' SSD normalized residual')
    return {'eager':True,'compiled':backend is not None,'cancellation':True,'scaled_decay':True,'leaf_decay':True,'boundary_carry':True}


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
    # Exercise more distinct input offsets than Dynamo's default limit (8),
    # plus a genuine partial tail. No change to tile/chunk geometry.
    length=9*tile+max(1,tile-2)
    generator=torch.Generator(device='cpu').manual_seed(71)
    def weight(*shape): return (torch.randn(*shape,generator=generator)*.1).to(dtype)
    class ProbeBlock(nn.Module):
        i: int
        mixer: Mamba3CPU

    with torch.random.fork_rng(devices=[]):
        block=ProbeBlock(); block.i=1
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
                         mamba_compile_backend=policy['mamba_compile_backend'] if backend is not None else None,
                         prefill_tile_tokens=tile,ssd_chunk_tokens=chunk,deferred_fusion=policy['deferred_fusion'])
    compiled=new(policy['mamba_prefill_compile_backend']); eager=new(None)
    try:
        ids=list(range(1,length+1))
        actual=compiled.run(ids).cpu(); expected=eager.run(ids).cpu()
        torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
        ca,ea=compiled.states[1],eager.states[1]
        delta=phase_difference(ca.angle.cpu(),ca.angle_low.cpu(),ea.angle.cpu(),ea.angle_low.cpu())
        torch.testing.assert_close(delta,torch.zeros_like(delta),atol=atol,rtol=0)
        for name in ('ssm','ssm_low','k','v'):
            a=getattr(ca,name).cpu(); b=getattr(ea,name).cpu()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise FloatingPointError('nonfinite prefill startup state: '+name)
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
        if compiled.pos!=length or compiled.states[1].ssm.dtype!=torch.float32 or compiled.states[1].angle.dtype!=torch.float32 or compiled.states[1].angle_low.dtype!=torch.float32:
            raise RuntimeError('compiled Mamba prefill startup state contract failed')
        torch.testing.assert_close(compiled.run([length+1]).cpu(),eager.run([length+1]).cpu(),atol=atol,rtol=rtol)
        ca,ea=compiled.states[1],eager.states[1]
        delta=phase_difference(ca.angle.cpu(),ca.angle_low.cpu(),ea.angle.cpu(),ea.angle_low.cpu())
        torch.testing.assert_close(delta,torch.zeros_like(delta),atol=atol,rtol=0)
        for name in ('ssm','ssm_low','k','v'):
            a=getattr(ca,name).cpu(); b=getattr(ea,name).cpu()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise FloatingPointError('nonfinite decode startup state: '+name)
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
        if compiled.pos!=length+1 or eager.pos!=length+1:
            raise RuntimeError('decode startup position contract failed')
        return {'tile_tokens':tile,'ssd_chunk_tokens':chunk,'prompt_tokens':length,'decode_tokens':1,'state':'fp32','parity':True}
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
                outputs=[prefill_mamba_block(block,piece,state,session.mamba_prefill_features,tile,project,mlp,
                           session.prefill_tile_tokens,session.ssd_chunk_tokens,dtype)
                         for piece in residual.split(HYBRID_PREFILL_TOKENS,dim=1)]
                output=outputs[0] if len(outputs)==1 else torch.cat(outputs,1)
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
