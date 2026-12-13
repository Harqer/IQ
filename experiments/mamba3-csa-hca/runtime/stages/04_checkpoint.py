begin_cell("checkpoint")
ROOT=ARTIFACTS; API=api
from iq_runtime import training as checkpoint_io
checkpoint_io.configure(api,budget_gib=SETTINGS.bucket_budget_gib)
from iq_runtime.training import path_sha,paths,get,read_manifests as manifests

with stage('checkpoint_recovery'):
    inventory=paths()
    orphan=[p for p in inventory if p.startswith(PREFIX+'/checkpoints/') and p.endswith('.pt') and p[:-3]+'.json' not in inventory]
    event('uncommitted_payloads_ignored',paths=orphan)
    best,_=manifests()
    assert best['step']>=MIN_STEP,'Refusing rollback below verified step 1053'
    if best['step']==MIN_STEP: assert best['training_sha256']==KNOWN_MANIFEST_SHA
    event('checkpoint.selected',step=best['step'],tokens=best['tokens_seen'],schema=best['schema'],sha256=best['training_sha256'],path=best['path'])
    # Reuse the selected manifest, avoiding another full manifest scan.
    manifest=best; checkpoint_path=ROOT/'checkpoint.pt'
    p=checkpoint_path
    if not p.exists() or path_sha(p)!=best['training_sha256']:
        tmp=ROOT/'checkpoint.download'
        API.download_bucket_files(BUCKET,files=[(best['path'],str(tmp))],raise_on_missing_files=True)
        if path_sha(tmp)!=best['training_sha256']: raise IOError('Checkpoint checksum mismatch')
        tmp.replace(p)
    state=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert state['step']==manifest['step'] and state['tokens_seen']==manifest['tokens_seen'] and state['schema']==manifest['schema']
    if 'config' not in state and 'configuration' in state: state['config']=state['configuration']
    cfg=state['config']
    assert isinstance(cfg,dict)
    event('checkpoint.verified',state_keys=list(state),foundation=cfg['foundation'],foundation_revision=cfg['foundation_revision'],tokenizer=cfg['tokenizer'],tokenizer_revision=cfg['tokenizer_revision'])
    if state['schema']!=10 or 'attention' not in state: raise RuntimeError('Schema 10 required')
    if SETTINGS.mode=='train':
        if not isinstance(state.get('migration'),dict) or not isinstance(state.get('cursor'),dict) or not isinstance(state.get('optimizer_updates'),int): raise RuntimeError('Missing continuation metadata; no reset allowed')
        if not all(k in state['migration'] for k in ('dataset','dataset_config','revision','skip_docs','seed','start_step','start_lr')): raise RuntimeError('Incomplete data/schedule identity')
    else: state={k:state[k] for k in ('config','attention')}
finish_cell('checkpoint')
