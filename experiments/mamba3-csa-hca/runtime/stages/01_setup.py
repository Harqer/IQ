PARITY_RECORD = None
import os, sys, subprocess, time, json, re, traceback, shutil, pathlib, contextlib, importlib.metadata, faulthandler, datetime
from pathlib import Path
import uuid
if 'RUN_ID' in globals() and 'torch' in sys.modules:
    if 'invalidate' in globals(): globals()['invalidate']('setup_reload_refused')
    if 'CELL_COMPLETED' in globals(): globals()['CELL_COMPLETED'].clear()
    raise RuntimeError('Restart the Colab runtime before beginning a new qualification run.')
BASE=Path('/content/iq-qualification'); BASE.mkdir(parents=True,exist_ok=True)
RUN_ID=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12]
WORK=BASE/'runs'/RUN_ID; WORK.mkdir(parents=True,exist_ok=False)
ARTIFACTS=BASE/'artifacts'; ARTIFACTS.mkdir(exist_ok=True)
from iq_runtime.backend import hardware_signals,select_backend
from iq_runtime.config import TPU_PINS,BUCKET,MIN_STEP,KNOWN_MANIFEST_SHA,MEMORY_RESERVE_BYTES,STAGES,TOTAL,LAYERS,PREFIX,positions,trained_context
RUN_SETTINGS=SETTINGS
DURABLE=None
COMPILER_KEY=None
COMPILER_ROOT=None
HARDWARE=hardware_signals()
TARGET="unselected"
def require_settings():
    if SETTINGS!=RUN_SETTINGS:
        CELL_COMPLETED.clear()
        invalidate('settings_changed')
        status('failed',stage='settings_gate',reason='configuration_changed')
        raise RuntimeError("Configuration changed after setup; restart the runtime and Run all.")
COMPILE_ATTENTION=SETTINGS.compile_attention
FULL_CONTEXT_TEST=SETTINGS.full_context_test
PROFILE_ACCELERATOR=SETTINGS.profile_accelerator
MIN_WARM_SPEEDUP=1.0
REPLAY_LOCK=SETTINGS.replay_lock
TRACE=WORK/'trace.jsonl'; TRACE.write_text('')
# Do not accidentally export results or parity artifacts from an earlier run.
for old_name in ('result.json','parity.json','layer-trace.jsonl','fault.log','setup.log','pip-check.txt','environment-lock.txt'):
    (WORK/old_name).unlink(missing_ok=True)
FAULT=WORK/'fault.log'; fault_file=open(FAULT,'a'); faulthandler.enable(file=fault_file,all_threads=True)
os.environ['HF_HOME']=str(ARTIFACTS/'hf-cache')
os.environ.setdefault('TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT',str(ARTIFACTS/'tpu-compile'))
if 'torch' in sys.modules and (SETTINGS.backend=='tpu' or (SETTINGS.backend=='auto' and HARDWARE[0])):
    raise RuntimeError('Start IQ in a fresh Python process so TorchTPU tracing and precision are configured before import.')
if SETTINGS.compiler_trace:
    os.environ['TORCH_TRACE']=str(WORK/'compiler-trace')
else:
    os.environ.pop('TORCH_TRACE',None)
os.environ['TORCH_SHOW_CPP_STACKTRACES']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_VERBOSITY']='warning'
PROMPT=SETTINGS.prompt
MAX_NEW_TOKENS=SETTINGS.max_new_tokens
# Gate inference on deterministic reference parity; not a performance sweep.
PARITY_ATOL=0.05
PARITY_RTOL=0.01
# No secret values in trace. Redact HF token patterns and Authorization headers.
def redact(s):
    s=re.sub(r'hf_[A-Za-z0-9_-]{10,}', '[REDACTED]', str(s))
    s=re.sub(r'(?i)(bearer\s+)[A-Za-z0-9._~+/-]+',r'\1[REDACTED]',s)
    return s

def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,default=str)); tmp.replace(path)

def status(state,**data):
    atomic_json(WORK/'qualification.json',{'run_id':RUN_ID,'state':state,'target':TARGET,'production_certified':False,**data})

def invalidate(reason):
    global PARITY_RECORD
    PARITY_RECORD=None
    for name in ('parity.json','result.json','benchmark.json','layer-trace.jsonl','training-result.json'):
        (WORK/name).unlink(missing_ok=True)
    status('invalidated',reason=reason)

# Completion tokens belong to this run only. Clear descendants BEFORE any rerun.
CELL_ORDER=('setup','auth','source','checkpoint','model','cache','dispatch','validation','generation')
CELL_COMPLETED=set()
def begin_cell(name):
    require_settings()
    i=CELL_ORDER.index(name)
    CELL_COMPLETED.difference_update(CELL_ORDER[i:])
    if i and CELL_ORDER[i-1] not in CELL_COMPLETED:
        invalidate('missing_cell_prerequisite')
        status('failed',stage=name,reason='missing_completed_'+CELL_ORDER[i-1])
        raise RuntimeError('Complete '+CELL_ORDER[i-1]+' successfully before '+name)
    if name not in ('setup','validation','generation'):
        invalidate(name+'_started')
def finish_cell(name):
    CELL_COMPLETED.add(name)

status('initializing',settings=SETTINGS.public())
atomic_json(WORK/'runtime-source-hashes.json',MODULE_HASHES)

def event(name, /, **data):
    entry={**data,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'event':name}
    line=redact(json.dumps(entry,default=str,ensure_ascii=False));
    with TRACE.open('a') as f: f.write(line+'\n')
    if name.endswith('error'):
        with TRACE.open('a') as f: f.flush(); os.fsync(f.fileno())
    print(line,flush=True)

@contextlib.contextmanager
def stage(name):
    start=time.perf_counter(); event('stage.start',stage=name)
    try: yield
    except BaseException as e:
        status('failed',stage=name,error=type(e).__name__); event('stage.error',stage=name,error=type(e).__name__,detail=redact(traceback.format_exc()))
        if globals().get('DURABLE') is not None:
            if callable(globals().get('persist_evidence')): persist_evidence('failure_'+name,profiles=True)
        raise
    else: event('stage.ok',stage=name,seconds=round(time.perf_counter()-start,3))

def cmd(args, log=True, **kw):
    p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,**kw)
    failure_detail=None
    for line in p.stdout:
        safe_line=redact(line.rstrip())
        print(safe_line,flush=True)
        if log and safe_line.startswith(("RuntimeError:", "AssertionError:", "ImportError:", "ModuleNotFoundError:", "ERROR:")):
            failure_detail=safe_line
        if log:
            with (WORK/'setup.log').open('a') as f: f.write(redact(line))
    if p.wait():
        detail=': '+failure_detail if failure_detail else ''
        raise RuntimeError(f'Command failed: {args[0]} (exit {p.returncode})'+detail)

with stage('dependencies'):
    assert shutil.disk_usage(BASE).free >= 10*1024**3, 'Need at least 10 GiB free disk'
    from packaging.version import Version
    def installed(name):
        try: return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: return None
    # Pin direct requirements recovered from the IQ source. Resolve transitive packages and capture exact versions.
    install=[sys.executable,'-m','pip','install','huggingface_hub==1.26.1','transformers==5.17.0','hf-xet','safetensors>=0.4.5','numpy>=1.26','sentencepiece','psutil','--report',str(WORK/'inference-install-report.json')]
    # Resolve a preinstalled Colab datasets package with the pinned hub without
    # importing it or requiring it on an inference-only clean environment.
    if SETTINGS.mode=='train' or installed('datasets') is not None:
        install+=['datasets=='+SETTINGS.datasets_version]
    if REPLAY_LOCK: install+=['-c',str(REPLAY_LOCK)]
    cmd(install)
    def prepare_and_probe(target):
        if target=='tpu':
            # Official TorchTPU CPU-wheel bootstrap. The known upstream example uses this version trio.
            need=any((installed(k) or '').split('+')[0]!=v for k,v in TPU_PINS.items()) or '+cu' in (installed('torch') or '')
            if need:
                if HARDWARE[1] and SETTINGS.backend=='auto': raise RuntimeError('TPU requires a destructive wheel replacement; preserving attached CUDA runtime. Select TPU explicitly in a fresh runtime.')
                if 'torch' in sys.modules: raise RuntimeError('Fresh runtime required: torch was imported before dependency installation.')
                cmd([sys.executable,'-m','pip','uninstall','-y','torchvision','torchaudio','torchtext','torch_xla'])
                cmd([sys.executable,'-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch=='+TPU_PINS['torch']])
                cmd([sys.executable,'-m','pip','install','torch_tpu=='+TPU_PINS['torch_tpu'],'libtpu=='+TPU_PINS['libtpu'],'torch=='+TPU_PINS['torch'],'--report',str(WORK/'tpu-install-report.json')])
        elif target=='cuda':
            if not shutil.which('nvidia-smi'): raise RuntimeError('Choose a GPU runtime.')
            cmd(['nvidia-smi'])
            if Version((installed('torch') or '0').split('+')[0])<Version('2.10'): raise RuntimeError('Need Colab CUDA PyTorch >=2.10')
            if SETTINGS.mode=='inference' and not shutil.which('ninja'): cmd([sys.executable,'-m','pip','install','ninja'])
        if target=='tpu':
            for name,version in TPU_PINS.items():
                if (installed(name) or '').split('+')[0]!=version: raise RuntimeError('TPU dependency pin changed: '+name)
        probe="from iq_runtime.backend import initialize,precision_scope; from huggingface_hub import HfApi; from transformers import AutoTokenizer; import torch,hf_xet; assert all(hasattr(HfApi,k) for k in ('list_bucket_tree','download_bucket_files','batch_bucket_files')); a=initialize("+repr(target)+"); print(a.identity()); "
        if target=='cpu_int8':
            probe+="from iq_runtime.quantized_cpu import configure_engine; configure_engine(); assert torch.isfinite(torch.ones(1)).all()"
        else:
            probe+="x=torch.full((2,2),300.,device=a.device); assert torch.isfinite(x@x).all(); a.sync(); assert a.info()[0]>=7*1024**3; exec(\"with precision_scope(a.device), torch.autocast(device_type=a.device.type,dtype=a.dtype):\\n assert (x@x).dtype==a.dtype\\n with torch.autocast(device_type=a.device.type,enabled=False): torch.testing.assert_close((x.float()@x.float()).cpu(),torch.full((2,2),180000.),rtol=1e-5,atol=1.)\")"
        if target=='tpu' and SETTINGS.mode=='inference':
            policy=SETTINGS.inference_policy(target)
            body=f"with eager_scope(a.device,{policy['deferred_fusion']!r}), precision_scope(a.device,{policy['attention_precision']!r}), torch.autocast(device_type='tpu',enabled=False):\n assert torch.isfinite((x@x).cpu()).all()"
            probe+="; from iq_runtime.backend import eager_scope; exec("+repr(body)+")"
        env=os.environ.copy(); env['PYTHONPATH']=str(SOURCE_REPO)+os.pathsep+env.get('PYTHONPATH','')
        cmd([sys.executable,'-c',probe],env=env)
    TARGET=select_backend(SETTINGS,*HARDWARE,prepare_and_probe,lambda target,exc:event('backend.probe_failed',target=target,detail=redact(str(exc))))
    event('backend.selected',target=TARGET, inference_policy=SETTINGS.inference_policy(TARGET) if SETTINGS.mode=='inference' else None)
    (WORK/'environment-lock.txt').write_text(redact(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)))
    dep_check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    (WORK/'pip-check.txt').write_text(redact(dep_check.stdout+dep_check.stderr))
    # Colab may contain unrelated conflicts; fail for inference dependency conflicts.
    from packaging.utils import canonicalize_name
    relevant={'torch','torch-tpu','libtpu','transformers','huggingface-hub','hf-xet','safetensors','numpy','tokenizers','sentencepiece','psutil','packaging','regex','requests','httpx','fsspec','datasets','pyarrow'}
    conflicts=[line for line in dep_check.stdout.splitlines() if line.split() and canonicalize_name(line.split()[0]) in relevant]
    if conflicts: raise RuntimeError('Inference dependency conflicts: '+redact(str(conflicts)))
    if REPLAY_LOCK:
        from packaging.requirements import Requirement
        # Verify exact pins from a portable pip freeze; unsupported editable/VCS records fail explicitly.
        for line in Path(REPLAY_LOCK).read_text().splitlines():
            if not line.strip() or line.startswith('#'): continue
            req=Requirement(line); actual=installed(req.name)
            if req.url or not actual or not req.specifier.contains(actual,prereleases=True): raise RuntimeError('Replay lock mismatch: '+req.name)
    # Check the actual runtime imports in a fresh process, before authentication
    # or any checkpoint/model download. Do not allocate an accelerator here.
    import_probe = """
from iq_runtime import backend, cache, checkpoint, config, model, persistence
from iq_runtime import profiling, qualification, quantized_cpu, cuda_reduction
from iq_model.state.mamba3_cpu import CPUConfig, Mamba3CPU, CPUMamba3State
from iq_model.attention.compressed import CompressedContextConfig, CompressedSparseContextAttention
print('IQ production imports OK', flush=True)
"""
    if SETTINGS.mode == 'train':
        import_probe += "\nimport datasets\nfrom iq_runtime import training\n"
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SOURCE_REPO) + os.pathsep + env.get('PYTHONPATH', '')
    cmd([sys.executable, '-B', '-c', import_probe], cwd=SOURCE_REPO, env=env)
    cmd(['hf','auth','login','--help'])
    status('dependencies_ready',replay_lock_checked=bool(REPLAY_LOCK))
    event('versions',**{k:importlib.metadata.version(k) for k in ('torch','transformers','huggingface_hub','hf-xet','safetensors','numpy')})
finish_cell("setup")
