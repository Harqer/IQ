begin_cell("validation")
if SETTINGS.mode=='inference' and TARGET!='cpu_int8':
    import gc, statistics, dataclasses, marshal, inspect
    from iq_runtime.reference_stream import ReferenceAttention, replay, TILE
    PARITY_RECORD=None
    # Invalidate disk and memory evidence before any new attempt, including failures before validation.
    for stale in ('parity.json','result.json','benchmark.json','layer-trace.jsonl'):
        (WORK/stale).unlink(missing_ok=True)
    status('validating')
    with stage('inference_input_validation'):
        from iq_runtime.config import resolve_inference_context
        from iq_runtime.prompt import prompt_ids
        TRAINED_CONTEXT=trained_context(manifest['step'])
        attention_configs=[b.mixer.core.config for b in model.blocks if b.i in LAYERS]
        POSITIONAL_LIMIT=min(z.max_position_embeddings for z in attention_configs)
        boundary=max(max(z.sliding_window,z.hca_compress_rate,z.csa_compress_rate)+2 for z in attention_configs)
        ids=prompt_ids(tokenizer,PROMPT,model.vocab_size)
        MAX_CONTEXT=resolve_inference_context(
            trained_tokens=TRAINED_CONTEXT,positional_limit=POSITIONAL_LIMIT,
            prompt_tokens=len(ids),new_tokens=MAX_NEW_TOKENS,
            minimum_window=boundary,requested_window=SETTINGS.inference_context_window)
        if MAX_CONTEXT>TRAINED_CONTEXT and not FULL_CONTEXT_TEST:
            raise RuntimeError('Extrapolation requires full requested-context qualification')
        CONTEXT_LIMITS={'trained_tokens':TRAINED_CONTEXT,'positional_limit':POSITIONAL_LIMIT,
                        'requested_window':SETTINGS.inference_context_window,'qualification_window':MAX_CONTEXT,
                        'request_tokens':len(ids)+MAX_NEW_TOKENS,'extrapolation':MAX_CONTEXT>TRAINED_CONTEXT}
        event('inference.context',**CONTEXT_LIMITS)
        if model.training: raise RuntimeError('Inference requires eval mode')
        policy=SETTINGS.inference_policy(TARGET)
        event('inference.policy',**policy)

    def make_session(capacity,trace=None,*,stream_context=False):
        # Page kernels have capacity-independent geometry. Admit the actual
        # session length, not the full context qualification bucket.
        static_attention=TARGET=='tpu' or policy['compile_backend'] is not None
        estimate=memory_admission(model,capacity,dtype,LAYERS,stream_context=stream_context)
        free,total=acc.info()
        if estimate['additional_bytes']>free: raise MemoryError(f'Admission refused: {estimate}, free={free}')
        event('memory.admission',**estimate,free_bytes=free,total_bytes=total)
        return IQSession(model,capacity,device,dtype,parallel_prefill,CPUMamba3State,LAYERS,trace=trace,static_decode=static_attention,ssd_chunk_fn=parallel_chunk,**policy)

    def memory_admission(model,capacity,dtype,attention_layers,*,stream_context=False):
        # Analytic *estimate*, not a compiler workspace bound. Resident weights already reflected in free bytes.
        weights=sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers()))
        cache=cache_budget(model,capacity,dtype,attention_layers)
        # Production uses bounded hybrid tiles. Keep the original independent
        # full-prefix qualification reference admitted separately: its dense
        # indexer and residual/MLP buffers still grow with context.
        reference_work=0
        production_work=0
        prefix_tile=min(HYBRID_PREFILL_TOKENS,capacity)
        page_workspace=attention_page_workspace_budget(model,capacity,dtype,attention_layers,query_tokens=prefix_tile)
        decode_workspace=attention_page_workspace_budget(model,capacity,dtype,attention_layers)
        for b in model.blocks:
            if b.i in attention_layers:
                z=b.mixer.core.config; k=capacity//z.csa_compress_rate if b.mixer.mode!='hca' else 0; h=capacity//z.hca_compress_rate if b.mixer.mode!='csa' else 0; q=min(128,capacity)
                reference_work=max(reference_work,4*(4*q*z.index_n_heads*k+4*q*z.num_attention_heads*(k+h+z.sliding_window)+2*q*min(k,z.index_topk)*z.head_dim+(min(capacity,z.sliding_window+q)+h+2*(z.sliding_window+min(k,z.index_topk)+h))*z.head_dim+q*z.num_attention_heads*z.head_dim+12*capacity*z.hidden_size))
                production_work=max(production_work,4*12*prefix_tile*z.hidden_size)
            else:
                c=b.mixer.config; tile=min(capacity,policy["prefill_tile_tokens"]); scan=min(tile,policy["ssd_chunk_tokens"])
                ssd=4*(24*min(16,c.nheads)*scan*c.headdim*c.d_state+8*c.nheads*c.headdim*c.d_state+8*c.nheads*scan*c.mimo_rank*c.d_state+8*c.nheads*(scan*c.mimo_rank)**2+8*c.nheads*scan*c.mimo_rank*(c.d_state+c.headdim)+tile*c.nheads*c.mimo_rank*(8*c.d_state+8*c.headdim))
                reference_work=max(reference_work,ssd+4*12*capacity*c.d_model)
                production_work=max(production_work,ssd+4*12*prefix_tile*c.d_model)
            mlp_width=b.mlp_fc1_weight.shape[0]+b.mlp_fc2_weight.shape[0]
            reference_work=max(reference_work,4*capacity*mlp_width*3)
            production_work=max(production_work,4*prefix_tile*mlp_width*3)
        production_work+=page_workspace
        if stream_context:
            # Replay holds its own compressed history. Same-input decode uses
            # two independent clones of one layer (never the live cache).
            # The dense comparison is separately admitted at its real size.
            reference_work=2*cache+production_work+stream_workspace(model,attention_layers)
        work=max(reference_work,production_work)
        return {'resident_weight_logical_bytes':weights,'maximum_persistent_cache_bytes':cache,'persistent_cache_bytes':cache,
                'estimated_workspace_bytes':work,'production_prefill_workspace_bytes':production_work,
                'full_prefix_reference_workspace_bytes':reference_work,'paged_attention_decode_workspace_bytes':decode_workspace,
                'reserve_bytes':MEMORY_RESERVE_BYTES,'additional_bytes':cache+work+MEMORY_RESERVE_BYTES}


    def stream_workspace(model,attention_layers):
        extra=0
        for block in model.blocks:
            if block.i in attention_layers:
                z=block.mixer.core.config
                # FP32 gathered winners, indices, stable merge and score tiles.
                width=256
                extra=max(extra,4*TILE*(6*z.index_topk*z.head_dim
                    +12*(z.index_topk+TILE)+4*TILE*z.index_n_heads
                    +8*z.num_attention_heads*(z.sliding_window+TILE+z.index_topk+width)))
        return extra+8*len(model.blocks)*model.hidden_size+4*sum(
            TILE*block.mixer.core.config.hidden_size for block in model.blocks if block.i in attention_layers)

    def context_reference(prefix):
        with eager_scope(device,policy['deferred_fusion']), precision_scope(device), torch.autocast(device_type=device.type,dtype=dtype):
            return replay(model,prefix,dtype,LAYERS)

    @torch.inference_mode()
    def reference_logits(tokens, original=False):
        # Full-prefix replay; original attention function is verbatim from the trainer.
        # Training-only gradient recomputation is deliberately excluded from both baselines.
        with eager_scope(device,policy['deferred_fusion']), precision_scope(device), torch.autocast(device_type=device.type,dtype=dtype):
            inp=torch.tensor([tokens],device=device,dtype=torch.long)
            query=torch.tensor([len(tokens)-1],device=device); target=torch.zeros(1,device=device,dtype=torch.long); retrieval=torch.zeros(1,device=device)
            if not original:
                hidden,_=model(inp,query,target,retrieval)
            else:
                hidden=F.embedding(inp,model.embedding).float()
                for block in model.blocks:
                    if block.i not in LAYERS:
                        hidden,_=block(hidden,query,target,retrieval)
                        continue
                    z=rms_norm_fp32(hidden.to(dtype),block.norm_weight,eps=1e-5)
                    y,_=original_attention_forward(block.mixer,z,query,target,retrieval)
                    hidden=hidden+y.float()
                    z=rms_norm_fp32(hidden.to(dtype),block.norm2_weight,eps=1e-5)
                    a,g=F.linear(z,block.mlp_fc1_weight).chunk(2,-1)
                    hidden=hidden+F.linear(a*F.silu(g),block.mlp_fc2_weight).float()
                hidden=rms_norm_fp32(hidden.to(dtype),model.final_norm,eps=1e-5)
            logits=F.linear(hidden[:,-1],model.head).float().squeeze(0)
        # Match the live session's output materialization/finite boundary; the
        # independent reference is not fused with its own comparison metrics.
        if not torch.isfinite(logits).all().item(): raise FloatingPointError('nonfinite reference logits')
        return logits

    def check_close(label,actual,expected,top=False,*,required=True):
        if actual.shape != expected.shape:
            event("parity",test=label,passed=False,reason="shape_mismatch",actual_shape=list(actual.shape),expected_shape=list(expected.shape))
            if required: raise AssertionError(label+" shape mismatch; generation is blocked")
            return False
        a,b=actual.float(),expected.float(); delta=a-b
        finite=torch.isfinite(a).all() & torch.isfinite(b).all()
        close=(delta.abs()<=PARITY_ATOL+PARITY_RTOL*b.abs()).all()
        agree=(a.argmax()==b.argmax()) if top else torch.ones((),device=a.device,dtype=torch.bool)
        # One host transfer for the result and numerical metrics.
        f,c,g,max_abs,rms=torch.stack((finite.float(),close.float(),agree.float(),delta.abs().max(),delta.square().mean().sqrt())).cpu().tolist()
        passed=bool(f and c and g)
        event('parity',test=label,max_abs=max_abs,rms=rms,finite=bool(f),top1=bool(g) if top else None,passed=passed,atol=PARITY_ATOL,rtol=PARITY_RTOL)
        if required and not passed: raise AssertionError(label+' parity failed; generation is blocked')
        return passed

    def qualify_live_prefill():
        """One live prompt gate before accepting any recovered qualification evidence."""
        session=make_session(len(ids)+MAX_NEW_TOKENS)
        try:
            actual=session.run(ids); expected=reference_logits(ids)
            check_close('live_prefill',actual,expected,top=True)
        except AssertionError:
            session.close()
            diagnostic=make_session(len(ids)+MAX_NEW_TOKENS)
            try:
                query=torch.tensor([len(ids)-1],device=device,dtype=torch.long)
                target=torch.zeros(1,device=device,dtype=torch.long)
                retrieval=torch.zeros(1,device=device)
                suspects={}
                def observe(block,residual,production):
                    reference,_=block(residual,query,target,retrieval)
                    check_close(f'prefill_block_{block.i}_same_input',production,reference,required=False)
                    if TARGET=='tpu' and policy['mamba_prefill_compile_backend'] and block.i not in LAYERS:
                        error=float((production.float()-reference.float()).abs().max().item())
                        if error>0 and ('first' not in suspects or error>suspects['worst'][0]):
                            sample=(error,block,residual.cpu(),production.cpu())
                            suspects.setdefault('first',sample)
                            suspects['worst']=sample
                replay=diagnostic.run(ids,prefill_observer=observe)
                check_close('prefill_diagnostic_replay_vs_live',replay,actual,required=False)
                seen=set()
                for _,block,residual,production in suspects.values():
                    if block.i in seen: continue
                    seen.add(block.i)
                    compare_mamba_prefill_modes(diagnostic,block,residual,production,query,target,retrieval,
                                                lambda label,a,b:check_close(label,a,b,required=False))
            except Exception as exc:
                event('prefill.diagnostic.error',detail=redact(str(exc)))
            finally: diagnostic.close()
            raise
        finally: session.close()
        return int(expected.argmax().item())

    from iq_runtime.qualification import qualify_decode_block, compare_mamba_prefill_modes, verify_ssd_state_arithmetic

    def reference_with_block_inputs(prefix):
        """Capture only the final-token tensors from the independent full-prefix oracle."""
        inputs={}; outputs={}; handles=[]
        def capture(block,args,out):
            inputs[block.i]=args[0][:,-1:].detach().clone()
            outputs[block.i]=out[0][:,-1:].detach().clone()
        try:
            for block in model.blocks:
                handles.append(block.register_forward_hook(capture))
            expected=reference_logits(prefix)
        finally:
            for handle in handles: handle.remove()
        return expected,inputs,outputs

    def qualify_decode_blocks(session, inputs, outputs):
        """Compare each production block with eager and independent full-prefix output."""
        with torch.inference_mode(), eager_scope(device,policy['deferred_fusion']), precision_scope(device), torch.autocast(device_type=device.type,dtype=dtype):
            for block in model.blocks:
                production=qualify_decode_block(session,block,inputs[block.i],check_close)
                check_close(f'production_block_{block.i}_reference',production,outputs[block.i])

    # Wall time is portable and includes dispatch/compilation. Device event time is CUDA-only.
    class Timer:
        def run(self,fn):
            acc.sync(); t=time.perf_counter(); out=fn(); acc.sync(); ms=(time.perf_counter()-t)*1000
            return out,ms,ms

    def qualified_functions():
        from iq_runtime.model import affine_tree_factors, compose_state_affine, affine_lane_prefix, affine_bank_prefix, affine_state_prefix, rotary_phase_prefix
        from iq_model.state.ssd_decay import affine_decay_apply, affine_decay_normalize, affine_decay_factors, affine_decay_from_log, apply_decay_factors, canonical_softplus, heavy_tail_activation, trapezoid_coefficients
        from iq_model.attention.compressed import compression_project, compression_pool, compressor_output_dtype
        from iq_runtime.cache import chronological_topk, chronological_ring_positions
        from iq_model.state.mamba3_cpu import trapezoid_state_sum, project_mamba_inputs
        from iq_model.norm import _two_sum, _two_product
        from iq_model.state.rotary_phase import _center_reduced, phase_center, phase_advance, rotary_increment, phase_sincos, phase_difference
        funcs=[project_mamba_inputs,_center_reduced,phase_center,phase_advance,rotary_increment,phase_sincos,phase_difference,verify_ssd_state_arithmetic,affine_decay_apply,affine_decay_normalize,affine_decay_factors,affine_decay_from_log,apply_decay_factors,canonical_softplus,heavy_tail_activation,trapezoid_coefficients,compression_project,compression_pool,compressor_output_dtype,affine_tree_factors,compose_state_affine,affine_lane_prefix,affine_bank_prefix,affine_state_prefix,trapezoid_state_sum,_two_sum,_two_product,rotary_phase_prefix,chronological_topk,chronological_ring_positions,rms_norm_fp32,store_recurrent_state,dense_mamba_decode,dense_mamba_decode_features,dense_mamba_decode_output,dense_mamba_prefill_features,dense_mamba_prefill_projection,prefill_mamba_block,dense_attention_decode,stop_token_ids,verified_trajectory,residual_mlp,prefill_recurrent,select_token,native_token_statistics,fixed_ssd_chunk,parallel_chunk,parallel_prefill,parallel_prefill_features,project_mamba_features,mimo_rank_contract,recurrent_step,fp32_einsum,fused_attention_values,compile_inference_graph,CompressorCache.seed,AttentionCache.prefill,AttentionCache.prefill_chunk,stable_topk,CompressorCache.__init__,CompressorCache.append,AttentionCache.__init__,AttentionCache.forward,IQSession.__init__,IQSession.run,IQSession._run_tile,AttentionCache.static_decode,AttentionCache.decode,CompressorCache.static_append,memory_admission,reference_logits,original_attention_forward,check_close,qualify_live_prefill,reference_with_block_inputs,qualify_decode_blocks,qualify_decode_block,type(model).forward,type(model.blocks[0]).forward]
        funcs.extend((prompt_ids,stream_workspace,context_reference,replay,ReferenceAttention.__init__,
                      ReferenceAttention.forward,ReferenceAttention._select))
        funcs.extend((SummaryPages.__init__,SummaryPages.resident_rows,SummaryPages.reserve,
                      SummaryPages.write,SummaryPages.values,SummaryPages.live_pages,SummaryPages.attention_pages,SummaryPages.bytes,
                      SummaryPages.expected_bytes,CompressorCache.values,CompressorCache.commit_static,AttentionCache.static_features,AttentionCache.select_csa,
                      PagedAttentionKernels.__init__,paged_csa_selection,paged_attention_values,merge_softmax_normalizer,rounded_attention_weights,hca_page_scores,canonical_index_projection,page_index_scores,
                      page_attention_scores,page_attention_sum,attention_output,attention_input_norm,
                      AttentionCache.check_storage,IQSession.check_storage,attention_page_workspace_budget))
        funcs.extend(f for b in model.blocks if b.i in LAYERS for f in (type(b.mixer).forward,type(b.mixer).rope,type(b.mixer).overlap,type(b.mixer).overlap_memory))
        funcs.extend(type(b.mixer.core).step for b in model.blocks if b.i not in LAYERS)
        return funcs

    def fingerprint():
        # Bind verification to this live model, tensor mutations, config, code, and runtime.
        def tensor_identity(t):
            try: v=t._version
            except RuntimeError: v=None
            return [id(t),v,list(t.shape),str(t.dtype),str(t.device)]
        funcs=qualified_functions()
        return hashlib.sha256(json.dumps({'manifest':manifest['training_sha256'],'revision':REV,'source':ORIGINAL_ATTENTION_SHA,'functions':[hashlib.sha256(marshal.dumps(inspect.unwrap(f).__code__)).hexdigest() for f in funcs], 'model_id':id(model),'tensors':[tensor_identity(t) for t in list(model.parameters())+list(model.buffers())], 'config':cfg,'attention_config':[dataclasses.asdict(b.mixer.core.config) for b in model.blocks if b.i in LAYERS], 'prompt':PROMPT,'ids':list(ids),'retokenized':prompt_ids(tokenizer,PROMPT,model.vocab_size),'training_mode':model.training,'tokenizer_id':id(tokenizer),'max_new':MAX_NEW_TOKENS,'context':MAX_CONTEXT,'dtype':str(dtype),'device':str(device),'hardware':acc.identity(),'run_id':RUN_ID,'source_digest':source_digest(),'model_artifacts':MODEL_ARTIFACTS,'environment':hashlib.sha256((WORK/'environment-lock.txt').read_bytes()).hexdigest(),'inference_policy':SETTINGS.inference_policy(TARGET),'stop_ids':sorted(stop_token_ids(tokenizer)),'profile_accelerator':PROFILE_ACCELERATOR,'full_context':FULL_CONTEXT_TEST,'memory_reserve':MEMORY_RESERVE_BYTES,'min_speedup':MIN_WARM_SPEEDUP,'tolerances':[PARITY_ATOL,PARITY_RTOL]},sort_keys=True,default=str).encode()).hexdigest()

    from iq_runtime.persistence import identity,qualification_valid,stable_code_hash
    PORTABLE_KEY=identity({'schema':1,'checkpoint':manifest['training_sha256'],'source':SOURCE_DIGEST,'modules':MODULE_HASHES,'notebook':NOTEBOOK_EXECUTION_HASH,'live_code':stable_code_hash(qualified_functions()),'model':MODEL_ARTIFACTS,'config':cfg,'attention_config':[dataclasses.asdict(b.mixer.core.config) for b in model.blocks if b.i in LAYERS],'hardware':acc.identity(),'environment':hashlib.sha256((WORK/'environment-lock.txt').read_bytes()).hexdigest(),'compiler_key':COMPILER_KEY,'policy':policy,'ids':ids,'stop':sorted(stop_token_ids(tokenizer)),'max_new':MAX_NEW_TOKENS,'context':MAX_CONTEXT,'full_context':FULL_CONTEXT_TEST,'tolerances':[PARITY_ATOL,PARITY_RTOL]})
    SESSION_KEY=identity({'qualification':PORTABLE_KEY,'session':SETTINGS.inference_session})
    REQUEST_KEY=identity({'checkpoint':manifest['training_sha256'],'model':MODEL_ARTIFACTS,'ids':ids,'stop':sorted(stop_token_ids(tokenizer)),'max_new':MAX_NEW_TOKENS,'session':SETTINGS.inference_session,'schema':1})
    with stage('live_prefill_parity'):
        live_first_token=qualify_live_prefill()
    record=None
    if DURABLE is not None and SETTINGS.persist_inference and SETTINGS.reuse_qualification:
        with stage('qualification_recovery'):
            saved=DURABLE.latest('qualification',PORTABLE_KEY,16*1024**2)
            if saved:
                recovered=json.loads(DURABLE.fetch(saved,WORK/'recovered-parity.json').read_bytes())
                if not qualification_valid(recovered,PORTABLE_KEY,MAX_NEW_TOKENS,stop_token_ids(tokenizer),MAX_CONTEXT,FULL_CONTEXT_TEST,len(tokenizer)):
                    raise RuntimeError('Saved qualification evidence failed compatibility checks')
                if live_first_token!=recovered['verified_ids'][0]: raise RuntimeError('Saved qualification first token changed')
                record=dict(recovered,context_limits=CONTEXT_LIMITS,source_run_id=recovered.get('source_run_id',recovered['run_id']),run_id=RUN_ID,fingerprint=fingerprint(),qualification_reused=True)
                event('qualification.reused',key=PORTABLE_KEY,source_run_id=record['source_run_id'])
    recovered_phases=[]
    def recover_phase(name):
        if DURABLE is None or not SETTINGS.persist_inference or not SETTINGS.reuse_qualification: return None
        key=identity({'qualification':PORTABLE_KEY,'phase':name})
        with stage('recover_'+name):
            saved=DURABLE.latest('qualification_phase',key,1024**2)
            if not saved: return None
            data=json.loads(DURABLE.fetch(saved,WORK/('recovered-'+name+'.json')).read_bytes())
            if data.get('schema')!=1 or data.get('key')!=key or data.get('phase')!=name or data.get('passed') is not True: raise RuntimeError('Invalid recovered phase evidence')
            if name=='context' and (not isinstance(data.get('context'),dict) or data['context'].get('context')!=MAX_CONTEXT or data['context'].get('passed') is not True): raise RuntimeError('Invalid recovered context-window evidence')
            recovered_phases.append(name)
            event('qualification.phase_reused',phase=name,source_run_id=data['run_id'])
            return data
    def commit_phase(name,context=None):
        if DURABLE is None or not SETTINGS.persist_inference: return
        key=identity({'qualification':PORTABLE_KEY,'phase':name})
        path=WORK/('phase-'+name+'.json')
        atomic_json(path,{'schema':1,'key':key,'phase':name,'passed':True,'context':context,'run_id':RUN_ID})
        with stage('commit_'+name): DURABLE.publish('qualification_phase',key,int(time.time()),path,{'run_id':RUN_ID,'phase':name})
        persist_compiler(name); persist_evidence(name)
    if record is None:
        if recover_phase('mimo') is None:
            with stage('mimo_independent_recurrence'), torch.inference_mode(), precision_scope(device), torch.autocast(device_type=device.type,enabled=False):
                rng=torch.Generator(device="cpu").manual_seed(123)
                for b in model.blocks:
                    if b.i in LAYERS: continue
                    m=b.mixer; c=m.config
                    x=torch.randn((1,17,c.d_model),generator=rng,device="cpu",dtype=torch.float32).to(device=device,dtype=dtype)*0.25
                    initial=CPUMamba3State.create(1,c,device=device,kv_dtype=dtype)
                    expected,st=parallel_prefill(m,x,initial,chunk_size=8)
                    actual=[]; recurrent=CPUMamba3State.create(1,c,device=device,kv_dtype=dtype)
                    for piece in x.split(1,dim=1):
                        y,recurrent=recurrent_step(m,piece,recurrent); actual.append(y)
                    check_close(f'mimo_{b.i}_outputs',torch.cat(actual,1),expected)
                    from iq_model.state.rotary_phase import phase_difference
                    delta=phase_difference(recurrent.angle,recurrent.angle_low,st.angle,st.angle_low)
                    check_close(f'mimo_{b.i}_angle',delta,torch.zeros_like(delta))
                    for key in ('ssm','ssm_low','k','v'): check_close(f'mimo_{b.i}_{key}',getattr(recurrent,key),getattr(st,key))
                    if TARGET=='tpu':
                        # Transfer one mixer at a time, compare on CPU using FP32 recurrence from pinned source.
                        cpu_m=Mamba3CPU(c,layer_idx=m.layer_idx,dtype=torch.float32,device='cpu')
                        cpu_m.load_state_dict({k:v.detach().cpu().float() for k,v in m.state_dict().items()},strict=True); cpu_m.eval()
                        cx=x.cpu().float(); cst=CPUMamba3State.create(1,c,device='cpu',kv_dtype=torch.float32)
                        cpu_out,cst=cpu_m.prefill(cx,cst)
                        check_close(f'mimo_{b.i}_cpu_fp32',torch.cat(actual,1).cpu(),cpu_out)
                        delta=phase_difference(recurrent.angle.cpu(),recurrent.angle_low.cpu(),cst.angle,cst.angle_low)
                        check_close(f'mimo_{b.i}_cpu_fp32_angle',delta,torch.zeros_like(delta))
                        for key in ('ssm','ssm_low','k','v'): check_close(f'mimo_{b.i}_cpu_fp32_{key}',getattr(recurrent,key).cpu(),getattr(cst,key))
                        del cpu_m,cx,cst,cpu_out
                    del x,expected,st,initial,recurrent,actual,y

            commit_phase('mimo')
        if recover_phase('attention') is None:
            with stage('attention_boundary_parity'), torch.inference_mode(), precision_scope(device), torch.autocast(device_type=device.type,dtype=dtype):
                rng=torch.Generator(device="cpu").manual_seed(456)
                for b in model.blocks:
                    if b.i not in LAYERS: continue
                    m=b.mixer; z=m.core.config
                    length=max(z.sliding_window,z.hca_compress_rate,z.csa_compress_rate)+2
                    assert length<=MAX_CONTEXT,'boundary fixture exceeds selected qualification window'
                    x=torch.randn((1,length,z.hidden_size),generator=rng,device="cpu",dtype=torch.float32).to(device=device,dtype=dtype)*0.25
                    q=torch.tensor([length-1],device=device); target=torch.zeros(1,device=device,dtype=torch.long); retrieval=torch.zeros(1,device=device)
                    expected,_=m(x,q,target,retrieval)
                    original,_=original_attention_forward(m,x,q,target,retrieval)
                    check_close(f'attention_{b.i}_original_policy',expected,original)
                    del original
                    if TARGET=='tpu':
                        cpu_m=type(m)(z,m.mode).to('cpu',dtype=torch.float32)
                        cpu_m.load_state_dict({k:v.detach().cpu().float() for k,v in m.state_dict().items()},strict=True); cpu_m.eval()
                        cpu_expected,_=cpu_m(x.cpu().float(),q.cpu(),target.cpu(),retrieval.cpu())
                        check_close(f'attention_{b.i}_cpu_fp32',expected.cpu(),cpu_expected)
                        del cpu_m,cpu_expected
                    def check_boundary(tag):
                        expected,_=m(x,q,target,retrieval)
                        cache=AttentionCache(m,length,device,dtype); out=[]
                        for piece in x[:,:-2].split(min(127,z.sliding_window),dim=1): out.append(cache.forward(m,piece))
                        for piece in x[:,-2:].split(1,dim=1): out.append(cache.decode(m,piece) if TARGET=="tpu" or policy["compile_backend"] is not None else cache.forward(m,piece))
                        check_close(f'attention_{b.i}_{tag}',torch.cat(out,1),expected)
                        cache.check_storage(); assert cache.pos==length
                        assert all(comp.count==length//comp.rate for _,comp in cache.compressors())
                        # Causality: compare an early prefix against its outputs in the full sequence.
                        shorter=min(length-1,z.csa_compress_rate+1)
                        partial=AttentionCache(m,length,device,dtype)
                        prefix=torch.cat([partial.forward(m,p) for p in x[:,:shorter].split(min(127,z.sliding_window),dim=1)],1)
                        check_close(f'attention_{b.i}_{tag}_causal',prefix,torch.cat(out,1)[:,:shorter])
                    check_boundary('boundary')
                    # Exercise active sparse selection at a short, independent boundary fixture.
                    # Temporary fixture config only; restore original config even if a test fails.
                    if m.mode!='hca' and length//z.csa_compress_rate>2:
                        try:
                            m.core.config=dataclasses.replace(z,index_topk=2)
                            check_boundary('forced_sparse_top2')
                        finally: m.core.config=z
                    del expected,x
                # Independently check the bounded selection against a full stable sort on adversarial ties.
                a=torch.tensor([[3.,3.,3.,2.,1.,-float('inf')],[0.,1.,2.,2.,2.,-float('inf')]],device=device)
                assert torch.equal(stable_topk(a,2),a.argsort(dim=-1,descending=True,stable=True)[...,:2])
                assert stable_topk(a,0).shape[-1]==0
                event('selection.fixture.ok',forced_sparse=True)

            commit_phase('attention')
        # Single selected-window qualification. A deterministic text prefix fills the context; the real prompt is unchanged for generation.
        context_record=None
        if FULL_CONTEXT_TEST:
            old_context=recover_phase('context')
            if old_context is not None: context_record=dict(old_context['context'],historical=True,source_run_id=old_context['run_id'])
            else:
                with stage('requested_context_parity'):
                    seed=tokenizer.encode(' Cache qualification checks causal context and recurrent memory.',add_special_tokens=False)
                    if not seed: raise RuntimeError('Empty qualification seed')
                    qlen=MAX_CONTEXT-2
                    prefix=(list(ids)+seed*((qlen+len(seed)-1)//len(seed)))[:qlen]
                    # Keep both dense oracles for actual generation. For a
                    # longer synthetic capacity probe, validate the independent
                    # streamed replay on the same checkpoint before using it.
                    streamed=qlen>4*TILE
                    if streamed:
                        sample=prefix[:2*TILE+3]
                        estimate=memory_admission(model,len(sample),dtype,LAYERS)
                        if estimate['additional_bytes']>acc.info()[0]:
                            raise MemoryError('Dense reference calibration does not fit')
                        dense=reference_logits(sample)
                        check_close('stream_vs_dense',context_reference(sample)[0],dense,top=True)
                        del dense
                    session=make_session(MAX_CONTEXT,stream_context=streamed)
                    try:
                        timer=Timer(); acc.reset_peak(); cached,first,_=timer.run(lambda:session.run(prefix,check_finite=False))
                        ref=context_reference(prefix)[0] if streamed else reference_logits(prefix)
                        check_close('requested_context_prefill',cached,ref,top=True)
                        tokens=list(prefix); times=[]
                        for i in range(2):
                            chosen=int(ref.argmax().cpu().item()); tokens.append(chosen)
                            (ref,block_inputs,block_outputs),rm,_=timer.run(lambda:context_reference(tokens) if streamed else reference_with_block_inputs(tokens))
                            qualify_decode_blocks(session,block_inputs,block_outputs)
                            # Collect the actual cascading final-token chain during the
                            # existing decode. No extra prefill or model replay.
                            live_inputs={}; live_outputs={}
                            def observe_decode(block,residual,output):
                                live_inputs[block.i]=residual
                                live_outputs[block.i]=output
                            cached,cm,_=timer.run(lambda:session.run([chosen],check_finite=False,decode_observer=observe_decode))
                            try:
                                check_close(f'requested_context_decode_{i}',cached,ref,top=True)
                            except AssertionError:
                                try:
                                    for block in model.blocks:
                                        check_close(f'actual_chain_{i}_block_{block.i}_input',live_inputs[block.i],block_inputs[block.i],required=False)
                                        check_close(f'actual_chain_{i}_block_{block.i}_output',live_outputs[block.i],block_outputs[block.i],required=False)
                                except Exception as exc:
                                    event('decode.diagnostic.error',detail=redact(str(exc)))
                                raise
                            finally:
                                del block_inputs,block_outputs,live_inputs,live_outputs
                            times.append({'cached_ms':cm,'reference_ms':rm,'reference_hooks':not streamed,'streamed_replay':streamed})
                        assert session.pos==MAX_CONTEXT
                        try: session.run([tokens[-1]])
                        except ValueError: pass
                        else: raise AssertionError('qualified context capacity guard failed')
                        context_record={'streamed_replay':streamed,'context':MAX_CONTEXT,'trained_tokens':TRAINED_CONTEXT,'extrapolation':MAX_CONTEXT>TRAINED_CONTEXT,'prefill_tokens':qlen,'decode_steps':2,'prefill_ms':first,'timings':times,'peak_allocated_bytes':acc.peak(),'passed':True}
                        event('requested_context.complete',**context_record)
                    finally: session.close()
                gc.collect()

                commit_phase('context',context_record)
        with stage('full_trajectory_parity'):
            gc.collect(); timer=Timer(); test=make_session(len(ids)+MAX_NEW_TOKENS)
            tokens=list(ids); verified=[]; timings=[]; original_checks=0
            stop=stop_token_ids(tokenizer)
            min_original=max(b.mixer.core.config.csa_compress_rate for b in model.blocks if b.i in LAYERS)
            try:
                acc.reset_peak()
                for i in range(MAX_NEW_TOKENS):
                    piece=ids if i==0 else [verified[-1]]
                    cached,cm,cw=timer.run(lambda:test.run(piece,check_finite=False))
                    expected,rm,rw=timer.run(lambda:reference_logits(tokens))
                    check_close(f'trajectory_{i:03d}',cached,expected,top=True)
                    chosen=int(expected.argmax().item())
                    # Independent unchanged training attention oracle at first eligible and final prefix.
                    # It has no valid zero-class retrieval CE for prefixes shorter than CSA rate.
                    if len(tokens)>=min_original and (original_checks==0 or i==MAX_NEW_TOKENS-1 or chosen in stop):
                        original=reference_logits(tokens,original=True)
                        check_close(f'training_oracle_{i:03d}',expected,original,top=True)
                        original_checks+=1; del original
                    verified.append(chosen); tokens.append(chosen)
                    variant=('prefill',) if i==0 else tuple((len(tokens)-1)%rate==0 for rate in sorted({v for b in model.blocks if b.i in LAYERS for v in (b.mixer.core.config.csa_compress_rate,b.mixer.core.config.hca_compress_rate)}))
                    timings.append({'index':i,'prefix_tokens':len(tokens)-1,'variant':variant,'cached_accelerator_wall_ms':cm,'reference_accelerator_wall_ms':rm,'cached_wall_ms':cw,'reference_wall_ms':rw})
                    test.check_storage(); assert test.pos==len(tokens)-1
                    if chosen in stop: break
                if not original_checks: event('training_oracle.full_model_skipped',reason='prefix shorter than original retrieval CE minimum; real-layer oracle checks completed')
                final_cache_bytes=test.bytes()
                # Explicit capacity rejection and closed-session rejection (no additional forward).
                test.capacity=test.pos
                try: test.run([verified[-1]])
                except ValueError: pass
                else: raise AssertionError('capacity guard failed')
            finally: test.close()
            try: test.run([verified[-1]])
            except RuntimeError: pass
            else: raise AssertionError('closed cache accepted input')
            # Publish only after every check. Never trust an old on-disk record as authority.
            record={'fingerprint':fingerprint(),'verified_ids':tuple(verified),'timings':timings,'original_checks':original_checks,'mimo_layers':18,'attention_layers':6,'checked_steps':len(verified),'cache_bytes':final_cache_bytes,'peak_allocated_bytes':acc.peak(),'peak_reserved_bytes':acc.peak_reserved(),'trained_context':context_record,'run_id':RUN_ID}
            atomic_json(WORK/'parity.json',record)
            event('parity.complete',steps=len(verified),original_full_model_checks=original_checks,context_limit=MAX_CONTEXT,cache_bytes=final_cache_bytes)
        record.update(context_limits=CONTEXT_LIMITS,portable_key=PORTABLE_KEY,qualification_reused=False,source_run_id=RUN_ID,recovered_phases=recovered_phases)
    atomic_json(WORK/'parity.json',record)
    PARITY_RECORD=record
    status("numerical_gate_passed",fingerprint=record["fingerprint"],trained_context=record['trained_context'],context_limits=CONTEXT_LIMITS,qualification_reused=record['qualification_reused'])
    if DURABLE is not None and SETTINGS.persist_inference:
        if not record['qualification_reused']:
            with stage('qualification_commit'):
                DURABLE.publish('qualification',PORTABLE_KEY,int(time.time()),WORK/'parity.json',{'run_id':RUN_ID,'full_context':FULL_CONTEXT_TEST})
        persist_compiler('qualification_complete'); persist_evidence('qualification_complete')

finish_cell('validation')
