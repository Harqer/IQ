begin_cell("checkpoint")
ROOT=ARTIFACTS; API=api
from iq_runtime.model import path_sha
from iq_runtime.config import SCHEMA, ARCHITECTURE

with stage('checkpoint_recovery'):
    if SETTINGS.mode=='train':
        from iq_runtime import training as checkpoint_io
        checkpoint_io.configure(api,budget_gib=SETTINGS.bucket_budget_gib)
        inventory=checkpoint_io.paths()
        orphan=[p for p in inventory if p.startswith(PREFIX+'/checkpoints/') and p.endswith('.pt') and p[:-3]+'.json' not in inventory]
        event('uncommitted_payloads_ignored',paths=orphan)
        best,_=checkpoint_io.read_manifests()
    else:
        best=INFERENCE_MANIFEST
        if best['schema']!=SETTINGS.inference_checkpoint_schema:
            raise RuntimeError('Inference checkpoint schema mismatch')
    event('checkpoint.selected',step=best['step'],tokens=best['tokens_seen'],schema=best['schema'],sha256=best['training_sha256'],path=best['path'])
    # Reuse the selected manifest, avoiding another full manifest scan.
    manifest=best; checkpoint_path=ROOT/'checkpoint.pt'
    p=checkpoint_path
    if not p.exists() or path_sha(p)!=best['training_sha256']:
        tmp=p.with_suffix('.download')
        API.download_bucket_files(BUCKET,files=[(best['path'],str(tmp))],raise_on_missing_files=True)
        if path_sha(tmp)!=best['training_sha256']: raise IOError('Checkpoint checksum mismatch')
        tmp.replace(p)
    state=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert state['step']==manifest['step'] and state['tokens_seen']==manifest['tokens_seen'] and state['schema']==manifest['schema']
    if 'config' not in state and 'configuration' in state: state['config']=state['configuration']
    cfg=state['config']
    assert isinstance(cfg,dict)
    event('checkpoint.verified',state_keys=list(state),foundation=cfg['foundation'],foundation_revision=cfg['foundation_revision'],tokenizer=cfg['tokenizer'],tokenizer_revision=cfg['tokenizer_revision'])
    legacy_cursor_verified=False
    if 'attention' not in state: raise RuntimeError('Missing attention parameters')
    if SETTINGS.mode=='train':
        if not isinstance(state.get('migration'),dict) or not isinstance(state.get('cursor'),dict) or not isinstance(state.get('optimizer_updates'),int): raise RuntimeError('Missing continuation metadata')
        if not all(k in state['migration'] for k in ('dataset','dataset_config','revision','skip_docs','seed','start_step','start_lr')): raise RuntimeError('Incomplete data/schedule identity')
    if state['schema']==10 and SETTINGS.mode=='train':
        legacy_cursor_state={k:state[k] for k in ('schema','step','cursor','migration','datasets_version') if k in state}
        # Prove the historical corpus before building the accelerator model.
        from transformers import AutoTokenizer
        if not re.fullmatch('[0-9a-f]{40}',str(cfg['tokenizer_revision'])):
            raise RuntimeError('Tokenizer revision must be immutable')
        replay_tokenizer=AutoTokenizer.from_pretrained(cfg['tokenizer'],revision=cfg['tokenizer_revision'],token=cli_token(),trust_remote_code=False)
        legacy=checkpoint_io.Data(replay_tokenizer,legacy_cursor_state,legacy_cursor_state['step'],legacy=True)
        legacy.qualify_legacy_cursor(legacy_cursor_state,legacy_cursor_state['step'],event)
        replay_version=legacy.version
        del legacy,replay_tokenizer,legacy_cursor_state
        state,manifest=checkpoint_io.start_recalibration(state,manifest,SETTINGS.recalibration_lr)
        state['datasets_version']=replay_version
        legacy_cursor_verified=True
        # The migration is local and uncommitted until a verified optimizer update.
        event('architecture.warm_start',source=state['calibration_source'],attention_modes=state['config']['attention_modes'],optimizer_reset=True,lr=state['migration']['start_lr'])
    elif state['schema']!=10 and (state['schema']!=SCHEMA or cfg.get('architecture')!=ARCHITECTURE or state.get('calibration_source',{}).get('sha256')!=manifest.get('source_sha256')):
        raise RuntimeError('Alternating checkpoint identity mismatch')
    elif SETTINGS.mode=='train' and SETTINGS.recalibration_lr is not None:
        raise RuntimeError('Changing learning rate on a committed calibration lineage is not allowed')
    if SETTINGS.mode!='train': state={k:state[k] for k in ('schema','config','attention')}
finish_cell('checkpoint')
