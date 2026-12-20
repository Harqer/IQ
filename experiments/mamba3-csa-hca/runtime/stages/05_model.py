begin_cell("model")
from iq_runtime import model as runtime_model
from iq_runtime.model import attention_states,parallel_prefill,parallel_prefill_features,project_mamba_features,mimo_rank_contract,parallel_chunk,original_attention_forward,ORIGINAL_ATTENTION_SHA
with stage('build_model'):
    assert set(attention_states(state))==set(LAYERS)
    model,tokenizer,cfg,MODEL_ARTIFACTS=runtime_model.build_model(state,device,dtype,target=TARGET,token=cli_token(),artifact_path=WORK/'model-artifacts.json',mode=SETTINGS.mode)
    assert len(model.blocks)==24 and model.vocab_size==128256 and model.hidden_size==2048
    assert len(tokenizer)==model.vocab_size
    assert all(p.device==device for p in model.parameters()) and all(b.device==device for b in model.buffers())
    if SETTINGS.mode=='train':
        if TARGET=='tpu' and SETTINGS.compile_training_ssd:
            runtime_model.parallel_chunk=torch.compile(runtime_model.parallel_chunk,backend='tpu',dynamic=False)
    else:
        model.eval().requires_grad_(False)
        del state
    if TARGET=='cpu_int8':
        from iq_runtime.quantized_cpu import validate_packed
        event('cpu.packed',**validate_packed(model))
    event('model.ready',blocks=len(model.blocks),attention_layers=LAYERS,vocab=len(tokenizer),allocated=acc.allocated(),reserved=acc.reserved())

if globals().get('DURABLE') is not None: persist_evidence('model_ready')
finish_cell('model')
