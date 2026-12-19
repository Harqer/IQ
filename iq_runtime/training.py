"""Schema-11 alternating attention recalibration; single authorized writer."""
import copy, hashlib, io, json, math, random, re, tempfile, time, importlib.metadata, contextlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute
from .config import BUCKET,PREFIX,FUSED_PREFIX,SCHEMA,ARCHITECTURE,STAGES,BATCH,TOTAL,TOKEN_TOTAL,context,positions,training_end,MEMORY_RESERVE_BYTES
from .checkpoint import StorageBudget, select_manifest
from .backend import precision_scope
from .dataset_cursor import CursorStream, CursorReplayMismatch, cursor_kind, prove_cursor
API=None
BUDGET=None

def configure(api,manifest_reader=None,budget_gib=12):
    global API,manifests,BUDGET
    API=api; manifests=manifest_reader or read_manifests; BUDGET=StorageBudget(budget_gib*1024**3,paths)

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def path_sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def paths(): return {x.path:x for x in API.list_bucket_tree(BUCKET,recursive=True) if x.type=='file'}
def get(p):
    with tempfile.TemporaryDirectory() as d:
        q=Path(d)/'file'; API.download_bucket_files(BUCKET,files=[(p,str(q))],raise_on_missing_files=True); return q.read_bytes()
def read_manifests(): return select_manifest(paths(),get)
def put(p,b):
    with BUDGET.lock:
        BUDGET.check(len(b)); API.batch_bucket_files(BUCKET,add=[(b,p)])
        if sha(get(p))!=sha(b): raise IOError('Remote verification failed: '+p)
def put_file(p,local,h):
    with BUDGET.lock:
        BUDGET.check(Path(local).stat().st_size+4096); API.batch_bucket_files(BUCKET,add=[(str(local),p)])
        with tempfile.TemporaryDirectory() as d:
            q=Path(d)/'payload'; API.download_bucket_files(BUCKET,files=[(p,str(q))],raise_on_missing_files=True)
            if path_sha(q)!=h: raise IOError('Remote verification failed: '+p)
def pack(x):
    b=io.BytesIO(); torch.save(x,b); return b.getvalue()
def unpack(b): return torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
def cpu(x):
    if torch.is_tensor(x): return x.detach().to('cpu',copy=True)
    if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,tuple): return tuple(cpu(v) for v in x)
    if isinstance(x,list): return [cpu(v) for v in x]
    return copy.deepcopy(x)

def named_trainable(model):
    return {n:p for n,p in model.named_parameters() if p.requires_grad}

def restore_optimizer(model,state,device):
    candidates=[v for v in state.values() if isinstance(v,dict) and isinstance(v.get('param_groups'),list) and isinstance(v.get('state'),dict)]
    if len(candidates)!=1: raise RuntimeError('Cannot uniquely identify original optimizer')
    saved={'state':candidates[0]['state'],'param_groups':copy.deepcopy(candidates[0]['param_groups'])}; groups=saved['param_groups']; current=named_trainable(model)
    if len(groups)!=1: raise RuntimeError('Original optimizer parameter groups differ; refuse reset')
    group=groups[0]; keys=group['params']; names=group.get('param_names')
    if names is None: raise RuntimeError('Schema 11 requires explicit optimizer parameter identities')
    if not isinstance(names,(list,tuple)) or len(keys)!=len(names) or len(set(keys))!=len(keys) or len(set(names))!=len(names) or set(names)!=set(current) or set(saved['state'])!=set(keys): raise RuntimeError('Optimizer parameter identity mismatch')
    params=[current[n] for n in names]
    for key,p in zip(keys,params):
        item=saved['state'][key]
        if not {'step','exp_avg','exp_avg_sq'}.issubset(item) or any(item[n].shape!=p.shape or item[n].dtype!=p.dtype or not bool(torch.isfinite(item[n]).all()) for n in ('exp_avg','exp_avg_sq')): raise RuntimeError('Optimizer parameter/state mismatch')
        if not bool(torch.isfinite(torch.as_tensor(item['step'])).all()) or float(item['step'])<0: raise RuntimeError('Invalid optimizer step')
    group.update(fused=device.type=='cuda',foreach=False,capturable=False,param_names=list(names))
    opt=torch.optim.AdamW([{'params':params,'param_names':list(names)}],lr=group['lr'],fused=device.type=='cuda',foreach=False)
    opt.load_state_dict(saved)
    return opt


def start_recalibration(source,manifest,lr_override=None):
    """Create an uncommitted, fresh calibration root without editing fused artifacts."""
    from .model import migrate_fused_attention
    if source.get('schema')!=10 or manifest.get('schema')!=10: raise ValueError('fused source required')
    config,attention=migrate_fused_attention(source)
    opt_candidates=[v for v in source.values() if isinstance(v,dict) and isinstance(v.get('param_groups'),list) and isinstance(v.get('state'),dict)]
    if len(opt_candidates)!=1 or len(opt_candidates[0]['param_groups'])!=1: raise RuntimeError('Cannot identify source optimizer hyperparameters')
    group=opt_candidates[0]['param_groups'][0]
    lr=float(group['lr'] if lr_override is None else lr_override)
    if not math.isfinite(lr) or lr<=0: raise ValueError('invalid recalibration learning rate')
    meta=copy.deepcopy(source['migration']); meta.update(start_step=0,start_lr=lr,seed=meta['seed']+source['step'])
    state={'schema':SCHEMA,'config':config,'attention':attention,'step':0,'tokens_seen':0,'optimizer_updates':0,
           'cursor':copy.deepcopy(source['cursor']),'migration':meta,'scaler':{},
           'calibration_source':{'sha256':manifest['training_sha256'],'step':source['step']},
           'initial_optimizer':{'lr':lr,'betas':list(group['betas']),'eps':group['eps'],'weight_decay':group['weight_decay'],'amsgrad':group.get('amsgrad',False)}}
    if 'datasets_version' in source: state['datasets_version']=source['datasets_version']
    root={'schema':SCHEMA,'step':0,'tokens_seen':0,'training_sha256':manifest['training_sha256']}
    return state,root


def fresh_recalibration_optimizer(model,state,device):
    if state.get('schema')!=SCHEMA or state.get('step')!=0 or state.get('optimizer_updates')!=0 or 'optimizer' in state:
        raise RuntimeError('Fresh optimizer only permitted at the uncommitted calibration root')
    named=named_trainable(model); kwargs=dict(state['initial_optimizer'])
    kwargs['betas']=tuple(kwargs['betas'])
    return torch.optim.AdamW([{'params':list(named.values()),'param_names':list(named)}],
                            **kwargs,fused=device.type=='cuda',foreach=False)

class Data:
    """Deterministic continuation with legacy document-count and iterator cursors."""
    def __init__(self,tokenizer,state,step,*,legacy=False):
        from datasets import load_dataset
        self.tok=tokenizer; self.meta=copy.deepcopy(state['migration']); self.legacy=legacy; self.prefix=FUSED_PREFIX if legacy else PREFIX
        self.version=importlib.metadata.version('datasets')
        if state.get('datasets_version',self.version)!=self.version: raise RuntimeError('Dataset library version differs from saved continuation')
        if not re.fullmatch('[0-9a-f]{40}',str(self.meta['revision'])): raise RuntimeError('Dataset must be pinned to saved revision')
        if state['schema']!=(10 if legacy else SCHEMA): raise RuntimeError('Dataset checkpoint schema mismatch')
        self.cursor=copy.deepcopy(state['cursor'])
        self.source=CursorStream(load_dataset,self.meta,self.cursor,len(self.tok),datasets_version=self.version)
        self.buffer=list(self.cursor['buffer']); self.cache_paths=paths()
    def restore_cursor(self,cursor):
        self.source.restore(cursor)
        self.cursor=copy.deepcopy(cursor); self.buffer=list(cursor['buffer'])
    def row(self,step,t):
        while len(self.buffer)<t+1:
            self.buffer+=self.tok(self.source.next_document()['text'],add_special_tokens=False)['input_ids']+[self.tok.eos_token_id]
        ids=self.buffer[:t+1]; self.buffer=self.buffer[t+1:]; retrieval=int(random.Random(self.meta['seed']+step).randrange(10)==0)
        q=t-2; target=0; labels=ids[1:]
        if retrieval:
            rng=random.Random(self.meta['seed']+step); key=rng.randrange(10000,99999); val=rng.randrange(10000,99999)
            prefix=self.tok(f'The access code for key {key} is {val}.\n',add_special_tokens=False)['input_ids']
            question=self.tok(f'\nWhat is the access code for key {key}?',add_special_tokens=False)['input_ids']
            answer=self.tok(f' {val}',add_special_tokens=False)['input_ids']
            start=rng.randrange(0,max(1,t//2-len(prefix))); ids[start:start+len(prefix)]=prefix
            tail=question+answer; ids[-len(tail):]=tail; q=t-len(answer); target=start//(self.meta.get('csa_rate',4) if self.legacy else 4)
            if not self.legacy:
                text=f'The access code for key {key} is {val}.\n'
                offset=text.index(f' is {val}')+4
                encoded=self.tok(text,add_special_tokens=False,return_offsets_mapping=True)
                answer_positions=[j for j,(a,b) in enumerate(encoded['offset_mapping']) if a<offset+len(str(val)) and b>offset]
                if not answer_positions or encoded['input_ids']!=prefix: raise RuntimeError('Cannot identify retrieval value span')
                target=(start+answer_positions[-1])//4
            labels=ids[1:]; labels[:q]=[-100]*q
        cur=self.source.snapshot(self.buffer)
        return {'ids':torch.tensor(ids[:-1]),'labels':torch.tensor(labels),'query':torch.tensor(q),'target':torch.tensor(target),'retrieval':torch.tensor(float(retrieval))},cur
    def validate_cached_row(self, row):
        """Reject malformed durable batches before they can reach the optimizer."""
        step=row['step']; t,_=context(step); b=row['batch']; vocab=len(self.tok)
        if set(b)!={'ids','labels','query','target','retrieval'}:
            raise RuntimeError('Invalid cached batch fields')
        for k,shape,dtype in (('ids',(t,),torch.long),('labels',(t,),torch.long),
                              ('query',(),torch.long),('target',(),torch.long),('retrieval',(),torch.float32)):
            x=b[k]
            if not torch.is_tensor(x) or x.shape!=shape or x.dtype!=dtype or x.device.type!='cpu':
                raise RuntimeError('Invalid cached batch tensor: '+k)
        ids,labels=b['ids'],b['labels']; q=int(b['query']); target=int(b['target']); r=float(b['retrieval'])
        expected=int(random.Random(self.meta['seed']+step).randrange(10)==0)
        if r!=expected or not 0<=q<t or not 0<=target<(q+1)//4:
            raise RuntimeError('Invalid cached retrieval metadata')
        if not bool(((ids>=0)&(ids<vocab)).all()) or not bool(((labels==-100)|((labels>=0)&(labels<vocab))).all()):
            raise RuntimeError('Invalid cached token IDs')
        if r==0 and (q!=t-2 or target!=0): raise RuntimeError('Invalid non-retrieval cached row')
        start=q if r else 0
        if not bool((labels[:start]==-100).all()) or not bool((labels[start:]>=0).all()) or not torch.equal(labels[start:-1],ids[start+1:]):
            raise RuntimeError('Invalid cached next-token labels')
        for name in ('before','after'):
            cur=row[name]
            if cursor_kind(cur,vocab)!=self.source.kind:
                raise RuntimeError('Invalid cached cursor representation: '+name)
        if self.source.kind=='document_count' and row['after']['docs_read']<row['before']['docs_read']:
            raise RuntimeError('Cached document count regressed')

    def _matching_cached_rows(self,position,cursor,*,ending=False):
        # In either direction only accept checksummed blocks anchored to this
        # exact cursor and original dataset identity.
        for p in sorted(self.cache_paths):
            m=re.fullmatch(re.escape(self.prefix)+r'/train\.cache/(\d+)-(\d+)-([0-9a-f]{64})\.pt',p)
            if not m: continue
            lo,hi=int(m[1]),int(m[2])
            wanted=position-1 if ending else position
            if not lo<=wanted<hi: continue
            raw=get(p)
            if sha(raw)!=m[3]: raise IOError('Data cache checksum mismatch')
            obj=unpack(raw); rows=obj['rows']; off=wanted-lo
            if not 0<=lo<hi<=TOTAL or len(rows)!=hi-lo or [r['step'] for r in rows]!=list(range(lo,hi)): raise RuntimeError('Invalid cached data range')
            if any(canonical(a['after'])!=canonical(b['before']) for a,b in zip(rows,rows[1:])): raise RuntimeError('Broken cached data cursor chain')
            if canonical(obj['meta'])!=canonical(self.meta): continue
            if canonical(rows[off]['after' if ending else 'before'])!=canonical(cursor): continue
            subset=rows[:off+1] if ending else rows[off:]
            for row in subset: self.validate_cached_row(row)
            return subset
        return None

    def cached_rows(self,start,cursor):
        return self._matching_cached_rows(start,cursor)

    def qualify_legacy_cursor(self,state,step,event):
        if 'datasets_version' in state:
            event('dataset.version_verified',version=self.version); return
        def replay(expected):
            actual,after=self.row(expected['step'],context(expected['step'])[0])
            try:
                validate_snapshot(expected['batch'],actual)
            except RuntimeError as exc:
                raise CursorReplayMismatch(f"Exact cached batch differs at row {expected['step']} under datasets {self.version}") from exc
            self.cursor=copy.deepcopy(after)
            return after
        proof=prove_cursor(self.cursor,step,
                           forward=self.cached_rows,
                           backward=lambda end,cursor:self._matching_cached_rows(end,cursor,ending=True),
                           restore=self.restore_cursor,replay=replay,
                           advanced=self.source.advanced,equal=lambda a,b:canonical(a)==canonical(b),
                           minimum_documents=3 if self.source.kind=='document_count' else 1)
        event('dataset.legacy_replay_verified',version=self.version,
              cursor_kind=self.source.kind,stream_advanced=True,
              minimum_documents=3 if self.source.kind=='document_count' else 1,**proof)
    def block(self,start,end,cursor):
        # Reuse a verified durable block covering this cursor; the producer owns stream state.
        if not 0<=start<end<=TOTAL or end>context(start)[1]: raise RuntimeError('Invalid requested data block range')
        if canonical(self.cursor)!=canonical(cursor): raise RuntimeError('Data cursor changed')
        cached=self.cached_rows(start,cursor)
        if cached:
            subset=cached[:end-start]
            self.restore_cursor(subset[-1]['after'])
            return subset
        rows=[]
        for step in range(start,end):
            before=copy.deepcopy(self.cursor); row,after=self.row(step,context(step)[0]); self.cursor=after; rows.append({'step':step,'batch':row,'before':before,'after':after})
        for row in rows: self.validate_cached_row(row)
        raw=pack({'meta':self.meta,'rows':rows}); p=f'{self.prefix}/train.cache/{start:06d}-{end:06d}-{sha(raw)}.pt'; put(p,raw); self.cache_paths[p]=True
        return rows

class RemoteWriter:
    def __init__(self,parent,event=None,source_sha=None): self.parent=parent; self.source_sha=source_sha; self.pool=ThreadPoolExecutor(max_workers=1); self.future=None; self.event=event; self.pending_step=None
    def wait(self):
        if self.future is not None:
            f=self.future; self.future=None; self.parent=f.result()
            if self.event: self.event('training.checkpoint_verified',step=self.pending_step,sha256=self.parent)
    def check(self):
        if self.future is not None and self.future.done(): self.wait()
    def save(self,snapshot):
        self.wait(); self.pending_step=snapshot['step']; self.future=self.pool.submit(self.write,snapshot,self.parent)
    def write(self,s,parent):
        if manifests()[0]['training_sha256']!=parent: raise RuntimeError('Another writer advanced checkpoint')
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'checkpoint.pt'; torch.save(s,f); validate_snapshot(s,torch.load(f,map_location='cpu',weights_only=True,mmap=True)); h=path_sha(f); stem=f'{PREFIX}/checkpoints/{s["step"]:06d}-{h}'
            p=stem+'.pt'; mp=stem+'.json'
            m={'schema':SCHEMA,'architecture':ARCHITECTURE,'source_sha256':self.source_sha,'step':s['step'],'tokens_seen':s['tokens_seen'],'training_sha256':h,'parent':parent,'path':p,'manifest_path':mp}
            manifest_bytes=canonical(m)
            # One local reservation covers the payload and manifest. The bucket has no cross-VM CAS.
            with BUDGET.lock:
                BUDGET.check(f.stat().st_size+max(4096,len(manifest_bytes)))
                if manifests()[0]['training_sha256']!=parent: raise RuntimeError('Another writer advanced checkpoint before payload upload')
                put_file(p,f,h)
                if manifests()[0]['training_sha256']!=parent: raise RuntimeError('Concurrent publication detected; leave orphan payload uncommitted')
                put(mp,manifest_bytes)
        best,allm=manifests()
        if best['training_sha256']!=h: raise RuntimeError('Concurrent writer detected')
        # Retain prior checkpoints; no remote deletion from this runtime.
        print('REMOTE CHECKPOINT VERIFIED',s['step'],flush=True); return h
    def close(self):
        try:self.wait()
        finally:self.pool.shutdown(wait=True)


def validate_snapshot(a,b):
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b): raise RuntimeError('Checkpoint serialization tensor mismatch')
    elif isinstance(a,dict):
        if a.keys()!=b.keys(): raise RuntimeError('Checkpoint serialization keys mismatch')
        for k in a: validate_snapshot(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        if type(a)!=type(b) or len(a)!=len(b): raise RuntimeError('Checkpoint serialization sequence mismatch')
        for x,y in zip(a,b): validate_snapshot(x,y)
    elif a!=b: raise RuntimeError('Checkpoint serialization scalar mismatch')

def training_objective(model,batch,den,nr):
    h,aux=model(batch['ids'],batch['query'],batch['target'],batch['retrieval'])
    y=batch['labels'].flatten(); h=h.reshape(-1,h.shape[-1]); lm=h.new_zeros((),dtype=torch.float32)
    def ce(x,labels): return F.cross_entropy(F.linear(x,model.head).float(),labels,reduction='sum',ignore_index=-100)
    for a,b in zip(h.split(128),y.split(128)): lm=lm+recompute(ce,a,b,use_reentrant=False)
    return lm/den+0.02*aux.sum()/max(1,nr)

def optimizer_steps(opt):
    # One host transfer per device rather than a sync per parameter (CUDA fused AdamW).
    steps=[torch.as_tensor(opt.state.get(p,{}).get('step',0)).detach() for g in opt.param_groups for p in g['params']]
    groups={}; result=[None]*len(steps)
    for i,t in enumerate(steps): groups.setdefault(t.device,[]).append((i,t.reshape(())))
    for entries in groups.values():
        values=torch.stack([t for _,t in entries]).cpu().tolist()
        for (i,_),v in zip(entries,values):
            if not math.isfinite(v) or v<0 or int(v)!=v: raise RuntimeError('Invalid optimizer step counter')
            result[i]=int(v)
    return result

def optimizer_update(model,opt,scaler,loss_fn,retries,event):
    """A failed AMP attempt never advances source rows, schedule or update count."""
    params=[p for p in model.parameters() if p.requires_grad]; before=optimizer_steps(opt)
    for attempt in range(retries+1):
        opt.zero_grad(set_to_none=True); loss=loss_fn()
        if not bool(torch.isfinite(loss.detach()).cpu()): raise FloatingPointError('Nonfinite forward objective')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        if any(p.grad is None for p in params): raise RuntimeError('Missing trainable gradient')
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False)
        if not bool(torch.isfinite(norm).cpu()):
            if not scaler.is_enabled(): raise FloatingPointError('Nonfinite gradients without loss scaler')
            # No optimizer call on this path, even if norm overflow was not registered by scaler.
            scaler.update(new_scale=scaler.get_scale()*scaler.get_backoff_factor())
            event('training.overflow',attempt=attempt+1,scale=scaler.get_scale())
            continue
        scaler.step(opt); scaler.update()
        if optimizer_steps(opt)!=[i+1 for i in before]: raise RuntimeError('Optimizer did not advance exactly once; cursor unchanged')
        return loss.detach(),norm.detach()
    raise FloatingPointError('Loss scaling recovery exhausted; committed checkpoint retained')

def verify_update(model,opt):
    tensors=list(named_trainable(model).values())+[v for st in opt.state.values() for v in st.values() if torch.is_tensor(v)]
    # Group by device: AdamW may maintain the scalar step counter on CPU.
    groups={}
    for t in tensors: groups.setdefault(t.device,[]).append(torch.isfinite(t).all())
    if not all(bool(torch.stack(flags).all().cpu()) for flags in groups.values()): raise FloatingPointError('Nonfinite parameter or optimizer state; publication blocked')

def training_admission(model,opt,acc,context_len,batch):
    # Estimate only, not proof of compiler workspace. The first real update is the acceptance test.
    trainable=sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    hidden=model.hidden_size; vocab=model.vocab_size
    # Checkpointed residuals, FP32 CE slab, attention/SSD temporary buffers and explicit reserve.
    residual=4*batch*context_len*hidden*(len(model.blocks)+2)
    ce=4*128*vocab*3; layer_work=0
    for b in model.blocks:
        z=getattr(b.mixer.core,'config',None)
        if hasattr(z,'index_n_heads'):
            k=context_len//z.csa_compress_rate if b.mixer.mode=='csa' else 0; h=context_len//z.hca_compress_rate if b.mixer.mode=='hca' else 0; q=min(context_len,128)
            layer_work=max(layer_work,4*batch*q*(4*z.index_n_heads*k+4*z.num_attention_heads*(k+h+z.sliding_window)+2*min(k,z.index_topk)*z.head_dim)+4*batch*(context_len*z.hidden_size*8+(min(context_len,z.sliding_window+q)+h+2*(z.sliding_window+min(k,z.index_topk)+h))*z.head_dim+q*z.num_attention_heads*z.head_dim))
        else:
            z=b.mixer.config; chunks=math.ceil(context_len/8)
            layer_work=max(layer_work,4*batch*(3*chunks*z.nheads*z.headdim*z.d_state+8*z.nheads*8*z.mimo_rank*z.d_state+12*context_len*z.d_model))
        layer_work=max(layer_work,4*batch*context_len*(b.mlp_fc1_weight.shape[0]+b.mlp_fc2_weight.shape[0])*3)
    work=residual+max(ce,layer_work)
    free,total=acc.info(); required=2*trainable+work+MEMORY_RESERVE_BYTES
    if free<required: raise MemoryError(f'Training admission estimate {required} exceeds free {free}')
    return {'estimated_additional_bytes':required,'free_bytes':free,'total_bytes':total,'workspace_estimate_bytes':work}

def run_training(model, opt, data, state, manifest, device, dtype, settings, event, acc=None, checkpoint_bytes=None):
    if device.type not in ('cuda','tpu') or not settings.publish_training or not settings.single_writer_confirmed:
        raise RuntimeError('Training requires explicit publication consent and an accelerator')
    if manifests()[0]['training_sha256']!=manifest['training_sha256']: raise RuntimeError('Checkpoint advanced; restart recovery')
    step=manifest['step']; updates=state['optimizer_updates']; cursor=copy.deepcopy(data.cursor)
    if data.meta['start_lr'] is None: raise RuntimeError('Missing recalibration scheduler origin')
    origin=data.meta['start_step']; start_lr=data.meta['start_lr']
    end_step=training_end(step,settings.train_rows)
    def lr_at(s):
        progress=(positions(s)-positions(origin))/max(1,TOKEN_TOTAL-positions(origin))
        return start_lr*(0.1+0.9*(1+math.cos(math.pi*progress))/2)
    if not math.isclose(opt.param_groups[0]['lr'],lr_at(step),rel_tol=1e-8,abs_tol=1e-12): raise RuntimeError('Saved learning rate disagrees with the continuation schedule')
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and dtype==torch.float16,init_scale=1024)
    saved_scaler=copy.deepcopy(state.get('scaler') or {})
    if saved_scaler and scaler.is_enabled(): scaler.load_state_dict(saved_scaler)
    if acc is None: raise RuntimeError('Training requires accelerator admission')
    if BUDGET is None: raise RuntimeError('Storage budget missing')
    if step==end_step: return {'step':step,'optimizer_updates':updates,'tokens_seen':positions(step),'sha256':manifest['training_sha256'],'complete_curriculum':step==TOTAL}
    # Conservative publication cost estimate (actual serialized bytes are checked again).
    checkpoint_bytes=max(1,checkpoint_bytes or 600*1024**2)+1024**2
    BUDGET.check(checkpoint_bytes)
    writer=RemoteWriter(manifest['training_sha256'],event,state['calibration_source']['sha256']); pool=ThreadPoolExecutor(max_workers=1); model.train()
    pending=None; qualified=set()
    def snapshot():
        return {'schema':SCHEMA,'calibration_source':copy.deepcopy(state['calibration_source']),'config':state['config'],'attention':model.attention(),'optimizer':cpu(opt.state_dict()),'step':step,'tokens_seen':positions(step),'optimizer_updates':updates,'cursor':copy.deepcopy(cursor),'migration':copy.deepcopy(data.meta),'scaler':scaler.state_dict() if scaler.is_enabled() else saved_scaler,'datasets_version':data.version}
    event('training.resume',step=step,end_step=end_step,updates=updates,backend=str(device),batch_override=settings.batch_override)
    try:
        while step<end_step:
            t,boundary=context(step)
            bs=min(settings.batch_override or BATCH[t],BATCH[t]) # do not silently exceed original per-context memory policy
            if settings.batch_override is not None and settings.batch_override>BATCH[t]: raise RuntimeError('Batch override exceeds original curriculum limit; qualify a larger batch separately')
            writer.check()
            rows=pending.result() if pending is not None else data.block(step,min(boundary,end_step,step+16),cursor)
            pending=None
            if not rows: raise RuntimeError('Empty data block')
            nxt=step+len(rows)
            if nxt<end_step:
                _,nb=context(nxt); pending=pool.submit(data.block,nxt,min(nb,end_step,nxt+16),copy.deepcopy(rows[-1]['after']))
            for off in range(0,len(rows),bs):
                writer.check()
                group=rows[off:off+bs]; n=len(group); begin=time.monotonic()
                if [r['step'] for r in group]!=list(range(step,step+n)) or canonical(group[0]['before'])!=canonical(cursor): raise RuntimeError('Dataset cursor mismatch')
                batch={k:torch.stack([r['batch'][k] for r in group]) for k in group[0]['batch']}; den=int((batch['labels']!=-100).sum()); nr=float(batch['retrieval'].sum())
                if not den: raise RuntimeError('Empty objective')
                batch={k:v.to(device,non_blocking=device.type=='cuda') for k,v in batch.items()}
                signature=(t,n)
                publish=(updates==state['optimizer_updates'] or (updates+1)%settings.checkpoint_every_updates==0 or step+n in (end_step,boundary))
                if publish:
                    writer.wait(); BUDGET.check(checkpoint_bytes)
                if signature not in qualified: acc.reset_peak(); event('training.admission',context=t,batch=n,**training_admission(model,opt,acc,t,n))
                def loss_fn():
                    with torch.autocast(device_type=device.type,dtype=dtype): return training_objective(model,batch,den,nr)
                with precision_scope(device): loss,norm=optimizer_update(model,opt,scaler,loss_fn,settings.overflow_retries,event)
                verify_update(model,opt)
                acc.sync()
                if signature not in qualified:
                    free,total=acc.info(); peak=acc.peak()
                    if peak is None or peak>total-MEMORY_RESERVE_BYTES or free<MEMORY_RESERVE_BYTES: raise MemoryError('Training first-update memory reserve not met; publication blocked')
                    event('training.first_update_verified',context=t,batch=n,peak_bytes=peak,free_bytes=free); qualified.add(signature)
                step+=n; updates+=1; cursor=copy.deepcopy(group[-1]['after'])
                for g in opt.param_groups:g['lr']=lr_at(step)
                event('training.update',step=step,updates=updates,context=t,batch=n,loss=float(loss.detach().cpu()),seconds=time.monotonic()-begin)
                if publish:
                    # First update is committed synchronously; subsequent immutable snapshots overlap compute.
                    writer.save(snapshot())
                    if updates==state['optimizer_updates']+1: writer.wait()
        writer.wait()
        return {'step':step,'optimizer_updates':updates,'tokens_seen':positions(step),'sha256':writer.parent,'complete_curriculum':step==TOTAL}
    finally:
        try: pool.shutdown(wait=True,cancel_futures=True)
        finally: writer.close()
