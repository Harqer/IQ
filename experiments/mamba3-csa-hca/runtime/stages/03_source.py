begin_cell("source")
import torch, psutil, hashlib, math, copy, tempfile
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download as _hf_download
from iq_runtime.backend import initialize,precision_scope,precision_probe,compile_inference_graph
with stage('source_and_accelerator'):
    if SETTINGS.mode=='inference':
        from iq_runtime.checkpoint import BucketReader
        INFERENCE_MANIFEST=BucketReader(api).select_inference(SETTINGS.inference_checkpoint_schema)
        event('checkpoint.preflight',schema=INFERENCE_MANIFEST['schema'],step=INFERENCE_MANIFEST['step'],sha256=INFERENCE_MANIFEST['training_sha256'])
    acc=initialize(TARGET); device,dtype=acc.device,acc.dtype
    def persist_compiler(label):
        if DURABLE is None or COMPILER_KEY is None: return
        try:
            acc.sync()
            path=WORK/'compiler-payload.bin'
            limit=SETTINGS.compiler_cache_max_mib*1024**2
            count=archive_tree(COMPILER_ROOT,path,limit)
            if not count: return
            from iq_runtime.persistence import digest
            previous=DURABLE.latest('compiler',COMPILER_KEY,limit+16*1024**2)
            if previous and previous['sha256']==digest(path): return
            seq=int(time.time()*100)-157783680000
            DURABLE.publish('compiler',COMPILER_KEY,seq,path,{'boundary':label,'target':TARGET,'files':count,'run_id':RUN_ID})
            event('compiler.cache.saved',key=COMPILER_KEY,files=count,boundary=label)
        except Exception as exc: event('compiler.cache.save_error',detail=redact(str(exc)))
    # Device, dtype, FP32 and autocast probes before any model download.
    if TARGET!='cpu_int8':
        a=torch.tensor([[300.,300.],[300.,300.]],device=device)
        with precision_scope(device), torch.autocast(device_type=device.type,dtype=dtype):
            assert (a@a).dtype==dtype, 'Accelerator autocast contract not satisfied'
            with torch.autocast(device_type=device.type,enabled=False):
                torch.testing.assert_close((a.float()@a.float()).cpu(),torch.full((2,2),180000.),rtol=1e-5,atol=1.)
        del a
        if SETTINGS.mode=='inference':
            compiled='tpu' if TARGET=='tpu' and any(SETTINGS.inference_policy(TARGET)[k] for k in ('compile_backend','mamba_compile_backend','mamba_prefill_compile_backend')) else None
            event('hardware.precision_verified',**precision_probe(device,backend=compiled,compute_dtype=dtype))
            prefill_policy=SETTINGS.inference_policy(TARGET)
            from iq_runtime.qualification import verify_mamba_bc_norm, verify_residual_rms_norm, verify_ssd_state_arithmetic
            event('hardware.mamba_bc_norm_verified',**verify_mamba_bc_norm(
                device,dtype,prefill_policy['mamba_prefill_compile_backend'],prefill_policy['deferred_fusion']))
            event('hardware.residual_rms_norm_verified',**verify_residual_rms_norm(
                device,dtype,compiled,prefill_policy['deferred_fusion']))
            event('hardware.ssd_state_arithmetic_verified',**verify_ssd_state_arithmetic(
                device,dtype,prefill_policy['mamba_prefill_compile_backend'],prefill_policy['deferred_fusion']))
            if prefill_policy['mamba_prefill_compile_backend']:
                from iq_runtime.qualification import verify_mamba_prefill_graph
                event('hardware.mamba_prefill_graph_verified',**verify_mamba_prefill_graph(device,dtype,prefill_policy,PARITY_ATOL,PARITY_RTOL))
            if TARGET=='cuda':
                from iq_runtime.cuda_reduction import verify_token_reduction
                verify_token_reduction(device)
                event('hardware.cuda_token_reduction_verified',architecture='sm75',threads=256)
    free,total=acc.info()
    event('hardware',**acc.identity(),free_bytes=free,total_bytes=total,available_ram=psutil.virtual_memory().available)
    if free<7*1024**3: raise MemoryError('Need at least 7 GiB free accelerator memory before model recovery')

    repo=SOURCE_REPO
    def source_digest():
        # Hash actual tracked bytes (including code beyond imports), reject local changes/untracked files.
        if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=all'],text=True).strip(): raise RuntimeError('IQ checkout is not clean')
        if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=REV: raise RuntimeError('IQ revision changed')
        h=hashlib.sha256()
        for name in subprocess.check_output(['git','-C',str(repo),'ls-files','-z']).decode().split('\0'):
            if not name: continue
            q=repo/name
            h.update(name.encode()+b'\0'); h.update(hashlib.sha256(q.read_bytes()).digest())
        return h.hexdigest()
    SOURCE_DIGEST=source_digest()
    event('source.verified',revision=REV,sha256=SOURCE_DIGEST)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(repo))
    from iq_model.state.mamba3_cpu import CPUConfig,Mamba3CPU,CPUMamba3State
    from iq_model.attention.compressed import CompressedContextConfig,CompressedSparseContextAttention

finish_cell('source')
