begin_cell("auth")
from huggingface_hub import HfApi, get_token
from huggingface_hub.constants import HF_TOKEN_PATH
with stage('authentication'):
    # Do not allow a different account's environment or Colab secret to override the CLI login.
    # Explicitly read the CLI-managed credential without printing it.
    def cli_token():
        p=Path(HF_TOKEN_PATH)
        return p.read_text().strip() if p.exists() else None
    def authorized():
        try:
            t=cli_token()
            if not t: return None
            a=HfApi(token=t)
            if a.whoami()['name']!='syndicatewaah': return None
            next(iter(a.list_bucket_tree(BUCKET,recursive=False)),None)
            return a
        except Exception: return None
    api=authorized()
    if api is None:
        print('Open the browser URL, enter the device code, and approve as Dexter.',flush=True)
        # Device code must be shown to you but is deliberately excluded from logs.
        env=os.environ.copy(); env.pop('HF_TOKEN',None); env.pop('HUGGING_FACE_HUB_TOKEN',None)
        cmd(['hf','auth','login','--format','agent','--force'],log=False,env=env)
        api=authorized()
    if api is None: raise RuntimeError('Login did not provide read access as syndicatewaah. Check the account and retry.')
    event('auth.ok',owner=api.whoami()['name'],bucket=BUCKET)
    from iq_runtime.persistence import DurableStore,identity,archive_tree,restore_tree,evidence_archive
    import hashlib, platform
    from iq_runtime.config import TPU_ALLOW_EXCESS_PRECISION
    if (SETTINGS.mode=='inference' and SETTINGS.persist_inference) or (SETTINGS.persist_compiler_cache and TARGET in ('tpu','cuda')):
        DURABLE=DurableStore(api,SETTINGS.bucket_budget_gib,ARTIFACTS/'durable')
    EVIDENCE_SEQUENCE=globals().get("EVIDENCE_SEQUENCE",0)
    COMPILER_RESTORE=None
    EVIDENCE_KEY=identity({'run_id':RUN_ID})
    def persist_evidence(label,profiles=False,required=False):
        global EVIDENCE_SEQUENCE
        if DURABLE is None or SETTINGS.mode!='inference' or not SETTINGS.persist_inference: return
        try:
            EVIDENCE_SEQUENCE+=1
            path=WORK/'remote-evidence.zip'
            count=evidence_archive(WORK,path,include_profiles=profiles,max_bytes=SETTINGS.evidence_max_mib*1024**2)
            DURABLE.publish('evidence',EVIDENCE_KEY,EVIDENCE_SEQUENCE,path,{'run_id':RUN_ID,'boundary':label,'files':count})
            event('durable.evidence.saved',boundary=label,key=EVIDENCE_KEY,sequence=EVIDENCE_SEQUENCE)
        except Exception as exc:
            event('durable.evidence.error',boundary=label,detail=redact(str(exc)))
            if required: raise RuntimeError('Durable inference needs bucket write permission and available storage') from exc
    if DURABLE is not None and SETTINGS.persist_compiler_cache and TARGET in ('tpu','cuda'):
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip() if TARGET=='cuda' else None
        COMPILER_KEY=identity({'target':TARGET,'driver':driver,'compiler_env':{k:os.environ.get(k) for k in ('XLA_FLAGS','TORCH_TPU_DEFER_AND_FUSE','TORCH_TPU_ENABLE_DEBUG_CHECKS','TORCH_TPU_LAUNCH_BLOCKING','TORCHINDUCTOR_FORCE_DISABLE_CACHES')},'platform':platform.platform(),'python':sys.version,'env':hashlib.sha256((WORK/'environment-lock.txt').read_bytes()).hexdigest(),'revision':REV,'modules':MODULE_HASHES,'notebook':NOTEBOOK_EXECUTION_HASH,'policy':SETTINGS.inference_policy(TARGET),'allow_excess_precision':TPU_ALLOW_EXCESS_PRECISION if TARGET=='tpu' else None,'mode':SETTINGS.mode,'compile_training_ssd':SETTINGS.compile_training_ssd})
        COMPILER_ROOT=ARTIFACTS/('native-compiler-'+COMPILER_KEY)
        if COMPILER_ROOT.is_symlink(): raise RuntimeError('Native compiler cache root must not be a symlink')
        COMPILER_ROOT.mkdir(exist_ok=True)
        if TARGET=='tpu':
            os.environ['TORCH_TPU_TIER2_COMPILATION_CACHE']='iq-'+COMPILER_KEY[:24]
            os.environ['TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT']=str(COMPILER_ROOT)
        else: os.environ['TORCHINDUCTOR_CACHE_DIR']=str(COMPILER_ROOT)
        try:
            if 'torch_tpu' in sys.modules: raise RuntimeError('TPU already initialized; restart the runtime for compiler recovery')
            if TARGET=='tpu' and any(COMPILER_ROOT.iterdir()):
                # Native cache is content-addressed and validated by TorchTPU on use.
                # Never overwrite a populated local cache with an older snapshot.
                event('compiler.cache.local_reuse',key=COMPILER_KEY)
            else:
                cached=DURABLE.latest('compiler',COMPILER_KEY,SETTINGS.compiler_cache_max_mib*1024**2+16*1024**2)
                if cached:
                    path=DURABLE.fetch(cached,ARTIFACTS/'compiler.download.bin')
                    if TARGET=='tpu':
                        restored=restore_tree(path,COMPILER_ROOT,SETTINGS.compiler_cache_max_mib*1024**2)
                        event('compiler.cache.restored',files=restored,key=COMPILER_KEY)
                    else: COMPILER_RESTORE=path
                else: event('compiler.cache.miss',key=COMPILER_KEY)
        except Exception as exc:
            event('compiler.cache.restore_error',detail=redact(str(exc))); COMPILER_RESTORE=None
    status('authenticated',owner='syndicatewaah')
    persist_evidence('authentication',required=SETTINGS.persist_inference)
finish_cell('auth')
