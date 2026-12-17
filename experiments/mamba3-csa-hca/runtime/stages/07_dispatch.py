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
            if legacy_cursor_state is not None:
                legacy=training.Data(tokenizer,legacy_cursor_state,legacy_cursor_state['step'],legacy=True)
                legacy.qualify_legacy_cursor(legacy_cursor_state,legacy_cursor_state['step'],event)
                state['datasets_version']=legacy.version
                del legacy,legacy_cursor_state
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
        tokens=tokenizer.encode(PROMPT,add_special_tokens=True)
        cap=len(tokens)+MAX_NEW_TOKENS
        cpu_trained_context=trained_context(manifest['step'])
        if not tokens or cap>min(SETTINGS.cpu_context_limit,cpu_trained_context): raise ValueError('CPU fallback context cap exceeded')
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
