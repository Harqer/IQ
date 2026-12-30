begin_cell("generation")
if SETTINGS.mode=='inference' and TARGET!='cpu_int8':
    # Remove stale result before evaluating the gate. A failed re-run cannot export prior success.
    for stale in ('result.json','benchmark.json','layer-trace.jsonl'):
        (WORK/stale).unlink(missing_ok=True)
    status('generation_pending')
    from iq_runtime.cache import verified_trajectory, stop_token_ids
    stop=stop_token_ids(tokenizer)
    # No generation without a current successful verification record.
    if not isinstance(globals().get('PARITY_RECORD'),dict) or PARITY_RECORD.get('fingerprint')!=fingerprint() or not verified_trajectory(PARITY_RECORD,MAX_NEW_TOKENS,stop):
        status('failed',stage='generation_gate',reason='missing_or_stale_parity'); (WORK/'parity.json').unlink(missing_ok=True)
        raise RuntimeError('Missing or stale parity verification. Run the validation cell successfully before generation.')
    with stage('cached_generation'):
        (WORK/'result.json').unlink(missing_ok=True)
        (WORK/'layer-trace.jsonl').unlink(missing_ok=True)
        # Production trace records the last enqueued layer even when an asynchronous CUDA fault occurs.
        # It does not synchronize each layer; a synchronous failure can be localized exactly.
        layer_events=[]
        def trace_layer(name,**kw): layer_events.append({'event':name,**kw})
        def flush_layers():
            if layer_events:
                with (WORK/'layer-trace.jsonl').open('a') as f:
                    f.write(''.join(redact(json.dumps(e))+'\n' for e in layer_events))
                layer_events.clear()
        session=None
        generated=[]; records=[]; decode_ms=[]; trace_flush_ms=[]; token_reporting_ms=[]
        durable=globals().get('DURABLE') if SETTINGS.persist_inference else None
        resumed_tokens=0; durable_checkpoint_ms=[]; prefill_ms=None; recovery_mode=None; recovery_wall_ms=0
        if durable is not None:
            from iq_runtime.persistence import save_session,read_session,restore_session,progress_record,validate_progress,replay_progress,identity
        try:
            session=make_session(len(ids)+MAX_NEW_TOKENS,trace=trace_layer)
            cache_bytes=session.bytes(); max_cache_bytes=session.allocated_bytes; free,total=acc.info()
            event('cache.allocated',bytes=cache_bytes,max_bytes=max_cache_bytes,capacity=session.capacity,free_bytes=free)
            acc.reset_peak()
            started=time.perf_counter()
            if durable is not None and SETTINGS.resume_inference:
                recovery_started=time.perf_counter()
                saved=durable.latest('session',SESSION_KEY,max_cache_bytes+16*1024**2)
                portable=durable.latest('progress',REQUEST_KEY,16*1024**2)
                if saved and portable and saved['sequence']==portable['sequence'] and saved['metadata']['tokens_sha256']!=portable['metadata']['tokens_sha256']:
                    raise RuntimeError('Native and portable inference progress conflict; use a new session name')
                if portable and (not saved or portable['sequence']>saved['sequence']):
                    data=json.loads(durable.fetch(portable,WORK/'progress-recovery.json').read_bytes())
                    generated,records=validate_progress(data,REQUEST_KEY,ids,PARITY_RECORD['verified_ids'],MAX_NEW_TOKENS)
                    if portable['sequence']!=len(generated) or portable['metadata']['tokens_sha256']!=identity(generated): raise RuntimeError('Portable token identity does not match commit')
                    replay_progress(session,ids,generated); flush_layers()
                    resumed_tokens=len(generated); recovery_mode='verified_token_replay'
                    event('session.replayed',tokens=resumed_tokens,source_run_id=portable['metadata']['run_id'])
                    # Save backend-specific cache immediately, even if the journal was already complete.
                    path=WORK/'session.pt'; save_session(session,ids,generated,records,SESSION_KEY,path)
                    durable.publish('session',SESSION_KEY,resumed_tokens,path,{'run_id':RUN_ID,'position':session.pos,'complete':resumed_tokens==len(PARITY_RECORD['verified_ids']),'tokens_sha256':identity(generated)})
                    path.unlink(missing_ok=True)
                elif saved:
                    snap=read_session(durable.fetch(saved,WORK/'session-recovery.pt'),SESSION_KEY,ids,PARITY_RECORD['verified_ids'],MAX_NEW_TOKENS,max_bytes=max_cache_bytes+16*1024**2)
                    if saved['sequence']!=len(snap['generated']) or saved['metadata']['tokens_sha256']!=identity(snap['generated']): raise RuntimeError('Saved token identity does not match commit')
                    restore_session(session,snap)
                    generated=list(snap['generated']); records=list(snap['records']); resumed_tokens=len(generated); recovery_mode='native_cache'
                    del snap
                    event('session.restored',tokens=resumed_tokens,position=session.pos,source_run_id=saved['metadata']['run_id'])
                recovery_wall_ms=(time.perf_counter()-recovery_started)*1000
            for i in range(resumed_tokens,len(PARITY_RECORD['verified_ids'])):
                piece=ids if i==0 else [generated[-1]]
                try:
                    step_started=time.perf_counter()
                    logits=session.run(piece,check_finite=False)
                    chosen,logprob=select_token(logits)
                    step_ms=(time.perf_counter()-step_started)*1000
                    if chosen!=PARITY_RECORD['verified_ids'][i]: raise RuntimeError(f'Generation diverged from verified trajectory at token {i}')
                    if resumed_tokens and i==resumed_tokens:
                        check_close('restored_cache_live_decode',logits,reference_logits(ids+generated),top=True)
                finally:
                    trace_started=time.perf_counter(); flush_layers(); trace_flush_ms.append((time.perf_counter()-trace_started)*1000)
                if i: decode_ms.append(step_ms)
                else:
                    prefill_ms=step_ms
                    event('prefill.complete',tokens=len(ids),generation_step_wall_ms=prefill_ms)
                reporting_started=time.perf_counter()
                generated.append(chosen)
                rec={'index':i+1,'id':chosen,'piece':tokenizer.decode([chosen]),'logprob':logprob,'generation_step_wall_ms':step_ms,'cache_position':session.pos}
                records.append(rec); event('decode.token',**rec)
                token_reporting_ms.append((time.perf_counter()-reporting_started)*1000)
                if durable is not None and (len(generated)%SETTINGS.inference_checkpoint_every_tokens==0 or chosen in stop or len(generated)==len(PARITY_RECORD['verified_ids'])):
                    checkpoint_started=time.perf_counter()
                    path=WORK/'session.pt'
                    # Commit small portable progress first: a failed native snapshot can be rebuilt by replay.
                    progress=WORK/'progress.json'; atomic_json(progress,progress_record(REQUEST_KEY,generated,records))
                    durable.publish('progress',REQUEST_KEY,len(generated),progress,{'run_id':RUN_ID,'backend':TARGET,'session_key':SESSION_KEY,'tokens_sha256':identity(generated)})
                    save_session(session,ids,generated,records,SESSION_KEY,path)
                    durable.publish('session',SESSION_KEY,len(generated),path,{'run_id':RUN_ID,'position':session.pos,'complete':chosen in stop or len(generated)==len(PARITY_RECORD['verified_ids']),'tokens_sha256':identity(generated)})
                    durable_checkpoint_ms.append((time.perf_counter()-checkpoint_started)*1000)
                    event('session.checkpoint.committed',tokens=len(generated),key=SESSION_KEY)
                    path.unlink(missing_ok=True)
                    persist_evidence('decode_'+str(len(generated)),profiles=True)
                    if len(durable_checkpoint_ms)==1: persist_compiler('first_decode_checkpoint')
                if chosen in stop: break
            elapsed=time.perf_counter()-started
            session.check_storage(); cache_bytes=session.bytes()
            acc.sync()
            free,total=acc.info(); peak=acc.peak(); reserved_peak=acc.peak_reserved()
            session.close(); session=None
            profile_result={'status':'not_requested'}
            profile_directory=WORK/('xprof' if TARGET=='tpu' else 'cuda-profile')
            if TARGET in ('tpu','cuda') and PROFILE_ACCELERATOR:
                from iq_runtime.profiling import capture_verified_decode
                try:
                    profile_result=capture_verified_decode(make_session,ids,generated,PARITY_RECORD['timings'],profile_directory,acc.sync,select_token,target=TARGET)
                except Exception as exc:
                    profile_result={'status':'capture_failed','error':redact(str(exc))}
                    event('profile.capture.error',detail=profile_result['error'])
                event('profile.capture',**profile_result)
            def p95(xs): return sorted(xs)[max(0,math.ceil(.95*len(xs))-1)] if xs else None
            # Matched forward timings from the validation run, no layer trace overhead on either path.
            matched=PARITY_RECORD['timings'][1:len(generated)]
            csum=sum(t['cached_accelerator_wall_ms'] for t in matched); rsum=sum(t['reference_accelerator_wall_ms'] for t in matched)
            cw=sum(t['cached_wall_ms'] for t in matched); rw=sum(t['reference_wall_ms'] for t in matched)
            result={'step':manifest['step'],'checkpoint_sha256':manifest['training_sha256'],'prompt':PROMPT,'continuation':tokenizer.decode(generated,skip_special_tokens=True),'generated_ids':generated,'prefill_and_first_token_wall_ms':prefill_ms,'decode_steps':len(decode_ms),'decode_step_wall_tokens_per_second':1000*len(decode_ms)/sum(decode_ms) if decode_ms and sum(decode_ms)>0 else None,'decode_step_wall_p50_ms':statistics.median(decode_ms) if decode_ms else None,'decode_step_wall_p95_ms':p95(decode_ms),'generation_wall_seconds':elapsed,'cache_bytes':cache_bytes,'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved_peak,'matched_baseline':{'decode_steps':len(matched),'cached_accelerator_wall_ms':csum,'uncached_accelerator_wall_ms':rsum,'accelerator_wall_speedup':rsum/csum if csum else None,'cached_wall_ms':cw,'uncached_wall_ms':rw,'wall_speedup':rw/cw if cw else None,'prefill':PARITY_RECORD['timings'][0],'method':'Same forced token stream and device; candidate and reference use HIGHEST; one validation pass, not a statistically rigorous benchmark.'},'tokens':records,'stop_reason':'eos' if generated[-1] in stop else 'max_new_tokens','parity_fingerprint':PARITY_RECORD['fingerprint'],'parity':'passed','inference_policy':SETTINGS.inference_policy(TARGET)}
            # Cold compilation is included in first-use samples; exclude those from the descriptive warm metric.
            # The validation run is matched but single-trajectory; no statistical SLO certification.
            seen=set(); warm=[]; cold=[]
            for sample in matched:
                variant=tuple(sample['variant'])
                (warm if variant in seen else cold).append(sample)
                seen.add(variant)
            warm_cached=sum(t['cached_wall_ms'] for t in warm); warm_ref=sum(t['reference_wall_ms'] for t in warm)
            warm_speedup=warm_ref/warm_cached if warm_cached else None
            report={'run_id':RUN_ID,'hardware':acc.identity(),'checkpoint_sha256':manifest['training_sha256'],'source_sha256':SOURCE_DIGEST,'context':PARITY_RECORD['trained_context'],'context_limits':CONTEXT_LIMITS,'numerical_gate_passed':True,'generation_passed':True,'inference_policy':SETTINGS.inference_policy(TARGET),'profile_requested':bool(TARGET in ('tpu','cuda') and PROFILE_ACCELERATOR),'profile_files':sum(1 for f in profile_directory.rglob('*') if f.is_file()),'compiler_trace_files':sum(1 for f in (WORK/'compiler-trace').rglob('*') if f.is_file()),'profile_capture':profile_result,'cold_variant_samples':cold,'warm_matched_samples':len(warm),'warm_matched_speedup':warm_speedup,'minimum_candidate_speedup':MIN_WARM_SPEEDUP,'candidate_speedup_passed':warm_speedup is not None and warm_speedup>=MIN_WARM_SPEEDUP,'peak_allocated_bytes':peak,'free_after_bytes':free,'total_runtime_bytes':total,'memory_reserve_passed':free>=MEMORY_RESERVE_BYTES and max(peak,PARITY_RECORD['peak_allocated_bytes'],(PARITY_RECORD['trained_context'] or {}).get('peak_allocated_bytes',0))<=total-MEMORY_RESERVE_BYTES,'production_certified':False,'unresolved':['Independent accelerator trace review: backend compile events and memory timeline','Fresh environment replay with resolved wheel hashes','Deployment-specific latency/concurrency/failure SLOs','Independent hardware acceptance review']}
            result.update(host_overhead={'trace_flush_ms':sum(trace_flush_ms),'token_reporting_ms':sum(token_reporting_ms),'generation_step_ms':(prefill_ms or 0)+sum(decode_ms),'scope':'Host trace flush and token reporting wall time; step time includes accelerator and selection/transfer, not a pure Python CPU metric.'},run_id=RUN_ID,hardware=acc.identity(),measurement='Generation step wall time includes forward, token selection and host transfer; excludes post-step trace and console writes, excludes separate profile capture. Matched qualification baseline uses synchronized forwards.',production_certified=False)
            result.update(context_limits=CONTEXT_LIMITS,recovery_mode=recovery_mode,recovery_wall_ms=recovery_wall_ms,resumed_tokens=resumed_tokens,current_run_generated_tokens=len(generated)-resumed_tokens,durable_checkpoint_wall_ms=sum(durable_checkpoint_ms),qualification_reused=bool(PARITY_RECORD.get('qualification_reused')),qualification_source_run_id=PARITY_RECORD.get('source_run_id',RUN_ID),inference_session_key=globals().get('SESSION_KEY') if durable else None)
            if resumed_tokens: result['measurement']+=' Resumed tokens excluded from current decode timings; saved token records retain prior timing.'
            report['recovered_qualification_phases']=PARITY_RECORD.get('recovered_phases',[])
            report['resumed_tokens']=resumed_tokens
            report['generation_executed_current_run']=len(generated)>resumed_tokens
            if report['recovered_qualification_phases'] or resumed_tokens:
                report['candidate_speedup_passed']=False # no complete fresh performance qualification
            if PARITY_RECORD.get('qualification_reused'):
                report['historical_qualification_timings']=True
                report['candidate_speedup_passed']=False
                report['warm_matched_speedup']=None
                result['matched_baseline']['historical']=True
            atomic_json(WORK/'result.json',result); atomic_json(WORK/'benchmark.json',report)
            candidate_pass=bool(report['candidate_speedup_passed'] and report['memory_reserve_passed'] and FULL_CONTEXT_TEST and (TARGET=='cuda' or COMPILE_ATTENTION) and (not PROFILE_ACCELERATOR or profile_result['status']=='captured_review_required'))
            status('workload_passed_review_required' if candidate_pass else 'qualification_incomplete_or_threshold_failed',**{k:v for k,v in report.items() if k not in ('run_id','production_certified')})
            print('\nPROMPT:',PROMPT,'\nIQ CONTINUATION:',result['continuation'],'\n')
            print(json.dumps(result['matched_baseline'],indent=2))
            event('generation.complete',count=len(generated),decode_step_wall_tps=result['decode_step_wall_tokens_per_second'],cache_bytes=cache_bytes,peak_allocated=result['peak_allocated_bytes'],peak_reserved=result['peak_reserved_bytes'])
            if durable is not None: persist_compiler('generation_complete'); persist_evidence('generation_complete',profiles=True)
        except BaseException:
            PARITY_RECORD=None
            (WORK/'parity.json').unlink(missing_ok=True)
            (WORK/'result.json').unlink(missing_ok=True)
            (WORK/'benchmark.json').unlink(missing_ok=True)
            raise
        finally:
            try: flush_layers()
            finally:
                if session is not None: session.close()

finish_cell('generation')
