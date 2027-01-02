begin_cell("dispatch")
if SETTINGS.mode=='train':
    if globals().get('TRAINING_ATTEMPTED'):
        (WORK/'training-result.json').unlink(missing_ok=True)
        status('failed',stage='training_gate',reason='repeated_training_attempt')
        raise RuntimeError('Restart and recover before another training attempt')
    TRAINING_ATTEMPTED=True
    (WORK/'training-result.json').unlink(missing_ok=True)
    with stage('resume_training'):
        from iq_runtime import training
        from iq_runtime.checkpoint import local_writer_lock
        with local_writer_lock(BASE/'training.lock'):
            if legacy_cursor_verified:
                opt=training.fresh_recalibration_optimizer(model,state,device)
            else:
                opt=training.restore_optimizer(model,state,device)
            data=training.Data(tokenizer,state,manifest['step'])
            data.qualify_legacy_cursor(state,manifest['step'],event)
            result=training.run_training(model,opt,data,state,manifest,device,dtype,SETTINGS,event,acc=acc,checkpoint_bytes=checkpoint_path.stat().st_size)
        atomic_json(WORK/'training-result.json',result)
        status('training_checkpoint_verified',**result)
        if globals().get('DURABLE') is not None: persist_compiler('training_complete')
elif TARGET=='cpu_int8':
    with stage('quantized_cpu_inference'), torch.inference_mode():
        from iq_runtime.quantized_cpu import smoke_mamba
        event('cpu.recurrent_smoke',**smoke_mamba(model,parallel_prefill,CPUMamba3State,LAYERS))
        from iq_runtime.prompt import prompt_ids
        tokens=prompt_ids(tokenizer,PROMPT,model.vocab_size)
        cap=len(tokens)+MAX_NEW_TOKENS
        from iq_runtime.config import resolve_inference_context
        cpu_trained_context=trained_context(manifest['step'])
        cpu_positional_limit=min(b.mixer.core.config.max_position_embeddings for b in model.blocks if b.i in LAYERS)
        cpu_window=resolve_inference_context(trained_tokens=cpu_trained_context,
            positional_limit=min(SETTINGS.cpu_context_limit,cpu_positional_limit),
            prompt_tokens=len(tokens),new_tokens=MAX_NEW_TOKENS,
            requested_window=SETTINGS.inference_context_window)
        event('cpu.inference.context',trained_tokens=cpu_trained_context,
              positional_limit=cpu_positional_limit,resource_limit=SETTINGS.cpu_context_limit,
              selected_window=cpu_window,request_tokens=cap,quality_qualified=False)
        session=IQSession(model,cap,device,dtype,parallel_prefill,CPUMamba3State,LAYERS)
        generated=[]
        try:
            for i in range(MAX_NEW_TOKENS):
                logits=session.run(tokens if i==0 else [generated[-1]])
                token=int(logits.argmax()); generated.append(token)
                event('cpu.token',index=i+1,token=token)
                if token==tokenizer.eos_token_id: break
            result={'run_id':RUN_ID,'checkpoint_sha256':manifest['training_sha256'],'backend':'cpu_int8','continuation':tokenizer.decode(generated,skip_special_tokens=True),'generated_ids':generated,'quantized_quality_qualified':False,'production_certified':False}
            atomic_json(WORK/'result.json',result); status('cpu_fallback_unqualified',**{k:v for k,v in result.items() if k not in ('run_id','production_certified')}); print(result['continuation'])
        finally: session.close()

else:
    with stage('inference_ready'):
        status('initialized',checkpoint_step=manifest['step'],revision=REV,device=str(device))
        event('inference.ready',checkpoint_step=manifest['step'],revision=REV,device=str(device))

finish_cell('dispatch')
