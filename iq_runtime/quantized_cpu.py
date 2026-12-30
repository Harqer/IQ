"""CPU inference candidate: native PyTorch packed INT8 projections and embeddings.
Attention gates/norms and recurrent accumulation remain FP32. No training.
"""
import torch

def configure_engine():
    for engine in ('x86','fbgemm','onednn'):
        if engine in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine=engine; return engine
    raise RuntimeError('No qualified x86 INT8 CPU engine; refusing dense fallback')

def linear(weight):
    w=weight.detach().to(device='cpu',dtype=torch.float32).contiguous()
    if w.ndim!=2 or not torch.isfinite(w).all(): raise ValueError('invalid linear weight')
    scale=w.abs().amax(1).clamp_min(1e-8)/127
    q=torch.quantize_per_channel(w,scale,torch.zeros(w.shape[0],dtype=torch.long),0,torch.qint8)
    out=torch.ao.nn.quantized.dynamic.Linear(w.shape[1],w.shape[0],bias_=False)
    out.set_weight_bias(q,None); return out.eval()

def embedding(weight):
    w=weight.detach().to(device='cpu',dtype=torch.float32).contiguous()
    lo=w.amin(1); hi=w.amax(1); scale=(hi-lo).clamp_min(1e-8)/255
    q=torch.quantize_per_channel(w,scale,-lo/scale,0,torch.quint8)
    e=torch.ao.nn.quantized.Embedding(w.shape[0],w.shape[1]); e.set_weight(q); return e.eval()

def quantize_mamba(mixer):
    # Only frozen, bias-free projections; the core recurrence calls them as modules.
    for name in ('in_proj','out_proj'):
        old=getattr(mixer.core,name)
        if old.bias is not None:raise RuntimeError('Unexpected Mamba projection bias')
        setattr(mixer.core,name,linear(old.weight))

def validate_packed(model):
    linears=[m for m in model.modules() if isinstance(m,torch.ao.nn.quantized.dynamic.Linear)]
    embeddings=[m for m in model.modules() if isinstance(m,torch.ao.nn.quantized.Embedding)]
    if len(linears)!=85 or len(embeddings)!=1: # 48 MLP, 36 Mamba projections, 1 head
        raise RuntimeError(f'Incomplete quantization: {len(linears)} linear, {len(embeddings)} embedding')
    if any(m.weight().dtype!=torch.qint8 for m in linears) or embeddings[0].weight().dtype!=torch.quint8: raise RuntimeError('Unexpected packed dtype')
    return {'int8_linears':len(linears),'int8_embeddings':len(embeddings),'engine':torch.backends.quantized.engine,'attention_precision':'fp32','quality_qualified':False}


@torch.inference_mode()
def smoke_mamba(model, prefill, state_type, attention_layers):
    """Exercise packed recurrent projections on a real loaded layer before fallback generation."""
    from .cache import recurrent_step
    b=next(b for b in model.blocks if b.i not in attention_layers)
    x=torch.zeros((1,2,model.hidden_size),dtype=torch.float32)
    state=state_type.create(1,b.mixer.config,device='cpu',kv_dtype=torch.float32)
    y,state=prefill(b.mixer,x,state,chunk_size=8)
    z,state=recurrent_step(b.mixer,x[:,:1],state)
    if y.shape!=x.shape or z.shape!=x[:,:1].shape or not all(bool(torch.isfinite(t).all()) for t in (y,z,state.angle,state.angle_low,state.ssm,state.ssm_low,state.k,state.v)):
        raise RuntimeError('Packed recurrent prefill/decode smoke test failed')
    return {'layer':b.i,'prefill_tokens':2,'decode_tokens':1,'finite':True,'quality_qualified':False}
