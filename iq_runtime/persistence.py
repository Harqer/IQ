"""Durable, immutable inference artifacts in a namespace separate from training.
Only authenticated owner-controlled buckets are trusted. No deletes or mutable head.
"""
import hashlib, json, re, tempfile, zipfile, math, shutil, marshal, types, inspect
from pathlib import Path, PurePosixPath
from .config import BUCKET
from .checkpoint import StorageBudget

PREFIX='iq-inference-v2-alternating'
HEX=re.compile(r'[0-9a-f]{64}')
KINDS={'qualification','qualification_phase','session','progress','compiler','evidence'}

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def identity(x): return hashlib.sha256(canonical(x)).hexdigest()
def stable_code_hash(functions):
    """Remove notebook cell path/line provenance, retain actual executable code."""
    def normalize(code):
        return code.replace(co_filename='',co_firstlineno=1,co_consts=tuple(normalize(x) if isinstance(x,types.CodeType) else x for x in code.co_consts))
    return identity([hashlib.sha256(marshal.dumps(normalize(inspect.unwrap(f).__code__))).hexdigest() for f in functions])

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

class DurableStore:
    def __init__(self,api,budget_gib,local):
        self.api=api; self.local=Path(local); self.local.mkdir(parents=True,exist_ok=True)
        self.budget=StorageBudget(budget_gib*1024**3,self.inventory)
    def inventory(self): return {x.path:x for x in self.api.list_bucket_tree(BUCKET,recursive=True) if x.type=='file'}
    def _download(self,path,dest):
        self.api.download_bucket_files(BUCKET,files=[(path,str(dest))],raise_on_missing_files=True)
    def _base(self,kind,key):
        if kind not in KINDS or not HEX.fullmatch(key): raise ValueError('invalid artifact namespace')
        return f'{PREFIX}/{kind}/{key}'
    def _verify(self,remote,sha,size,dest):
        self._download(remote,dest)
        if dest.stat().st_size!=size or digest(dest)!=sha: raise IOError('Durable artifact checksum mismatch: '+remote)
    def publish(self,kind,key,sequence,file,metadata):
        base=self._base(kind,key); file=Path(file)
        if type(sequence) is not int or not 0<=sequence<10**12: raise ValueError('invalid sequence')
        sha=digest(file); size=file.stat().st_size
        if size<=0: raise ValueError('empty durable payload')
        payload=f'{base}/blobs/{sha}'
        record={'schema':1,'kind':kind,'key':key,'sequence':sequence,'sha256':sha,'size':size,'payload':payload,'metadata':metadata}
        raw=canonical(record); rh=hashlib.sha256(raw).hexdigest(); marker=f'{base}/commits/{sequence:012d}-{rh}.json'
        with self.budget.lock, tempfile.TemporaryDirectory(dir=self.local) as tmp:
            inv=self.inventory(); check=Path(tmp)/'check'
            self.budget.check((0 if payload in inv else size)+(0 if marker in inv else len(raw)))
            if payload not in inv: self.api.batch_bucket_files(BUCKET,add=[(str(file),payload)])
            self._verify(payload,sha,size,check)
            if marker not in inv: self.api.batch_bucket_files(BUCKET,add=[(raw,marker)])
            self._verify(marker,rh,len(raw),check)
        return record
    def latest(self,kind,key,max_bytes):
        base=self._base(kind,key); inv=self.inventory(); candidates=[]
        for p,x in inv.items():
            if not p.startswith(base+'/commits/'): continue
            m=re.fullmatch(r'(\d{12})-([0-9a-f]{64})\.json',p.rsplit('/',1)[-1])
            if not m: raise ValueError('invalid commit marker '+p)
            candidates.append((int(m[1]),p,m[2],x.size))
        if not candidates: return None
        def read(candidate):
            seq,p,rh,n=candidate
            if not 0<n<=1024*1024: raise ValueError('invalid commit size')
            with tempfile.TemporaryDirectory(dir=self.local) as tmp:
                q=Path(tmp)/'manifest'; self._verify(p,rh,n,q); r=json.loads(q.read_bytes())
            sha=r.get('sha256',''); size=r.get('size')
            if (r.get('schema'),r.get('kind'),r.get('key'),r.get('sequence'))!=(1,kind,key,seq) or not isinstance(sha,str) or not HEX.fullmatch(sha) or r.get('payload')!=f'{base}/blobs/{sha}' or type(size) is not int or not 0<size<=max_bytes or r['payload'] not in inv or inv[r['payload']].size!=size or not isinstance(r.get('metadata'),dict):
                raise ValueError('invalid durable artifact manifest')
            return r
        selected=max(candidates); record=read(selected)
        # No last-writer-wins across conflicting token streams at one boundary.
        if kind in ('session','progress'):
            h=record['metadata'].get('tokens_sha256')
            if not isinstance(h,str) or not HEX.fullmatch(h): raise ValueError('missing token identity')
            for c in candidates:
                if c[0]==selected[0] and c!=selected and read(c)['metadata'].get('tokens_sha256')!=h:
                    raise RuntimeError('Conflicting durable generation at the same token boundary; use a new session name')
        return record
    def fetch(self,record,dest):
        dest=Path(dest); tmp=dest.with_suffix(dest.suffix+'.download')
        try:
            self._verify(record['payload'],record['sha256'],record['size'],tmp); tmp.replace(dest)
        finally: tmp.unlink(missing_ok=True)
        return dest

# Cache tensors are serialized on CPU, never device handles or executable Python.
def slots(session, *, snapshot=False):
    from .cache import AttentionCache
    for layer,state in sorted(session.states.items()):
        if isinstance(state,AttentionCache):
            yield f'{layer}.local',state.local
            for name,comp in state.compressors():
                yield f'{layer}.{name}.pool',comp.bank.snapshot_cpu() if snapshot else comp.values()
                for field in ('pending_k','pending_g','prev_k','prev_g'):
                    v=getattr(comp,field)
                    if v is not None: yield f'{layer}.{name}.{field}',v
        else:
            for field in ('angle','angle_low','ssm','ssm_low','k','v'): yield f'{layer}.{field}',getattr(state,field)

def write_session_archive(data, path):
    """Losslessly compress inactive-session tensors, not the active recurrence.

    Keep the ordinary PyTorch ZIP if deflation cannot reduce its size. Stream
    archive members through bounded buffers and publish only the complete file.
    """
    import torch
    path=Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        raw=Path(tmp)/'raw.pt'
        packed=Path(tmp)/'packed.pt'
        torch.save(data,raw)
        with zipfile.ZipFile(raw) as src, zipfile.ZipFile(
            packed,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,
        ) as dst:
            for item in src.infolist():
                with src.open(item) as inp, dst.open(item.filename,'w',force_zip64=True) as out:
                    shutil.copyfileobj(inp,out,1024*1024)
        selected=packed if packed.stat().st_size<raw.stat().st_size else raw
        selected.replace(path)


def load_session_archive(path, max_bytes):
    """Bound expanded storage before passing the weights-only ZIP to Torch."""
    import torch
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError('invalid session archive budget')
    with zipfile.ZipFile(path) as archive:
        names=set()
        total=0
        for item in archive.infolist():
            total+=item.file_size
            if (item.filename in names or item.is_dir()
                or item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
                or total>max_bytes):
                raise ValueError('invalid or oversized session archive')
            names.add(item.filename)
    return torch.load(path,map_location='cpu',weights_only=True)


def save_session(session,ids,generated,records,key,path):
    if not session.valid or not generated or session.pos!=len(ids)+len(generated)-1: raise ValueError('session boundary mismatch')
    from .cache import AttentionCache
    for state in session.states.values():
        if isinstance(state,AttentionCache):
            state.check_storage()
            if state.pos!=session.pos or any((c.count,c.tail)!=divmod(session.pos,c.rate) for _,c in state.compressors()): raise ValueError('attention cache position mismatch')
    data={'schema':1,'phase_format':'half-turn-pair-fp32-v1','attention_format':'logical-summary-rows-v1','key':key,'position':session.pos,'capacity':session.capacity,'generated':list(generated),'records':list(records),'tensors':{k:v if k.endswith('.pool') else v.detach().to('cpu',copy=True) for k,v in slots(session,snapshot=True)}}
    write_session_archive(data,path)

def read_session(path,key,ids,verified,maximum,*,max_bytes):
    d=load_session_archive(path,max_bytes)
    if not isinstance(d,dict) or d.get('phase_format')!='half-turn-pair-fp32-v1' or d.get('attention_format') not in (None,'logical-summary-rows-v1'): raise ValueError('invalid saved session')
    g,records=validate_progress(d,key,ids,verified,maximum)
    if d.get('position')!=len(ids)+len(g)-1 or d.get('capacity')!=len(ids)+maximum or not isinstance(d.get('tensors'),dict): raise ValueError('saved cache boundary mismatch')
    return d

def restore_session(session,data):
    import torch
    from .cache import AttentionCache
    if not session.valid or session.pos or session.capacity!=data['capacity']: raise ValueError('restore requires empty compatible session')
    dst=dict(slots(session)); src=data['tensors']; pos=data['position']
    if data.get('attention_format') not in (None,'logical-summary-rows-v1'): raise ValueError('invalid attention cache format')
    if set(dst)!=set(src) or type(pos) is not int or not 0<pos<=session.capacity: raise ValueError('cache structure mismatch')
    pools={}
    for layer,state in session.states.items():
        if isinstance(state,AttentionCache):
            if state.pos or state.capacity<pos:
                raise ValueError('invalid saved attention position')
            for name,comp in state.compressors():
                if comp.count or comp.tail or comp.bank.used or comp.bank.pages:
                    raise ValueError('restore requires empty compressor')
                pools[f'{layer}.{name}.pool']=comp
    # Validate every tensor and the position-derived logical shape before
    # allocating or copying any state. Old dense snapshots can be restored
    # only when their unused suffix really contains initialized zero slots.
    normalized={}
    for k,v in dst.items():
        t=src[k]
        shape=v.shape
        if k in pools:
            comp=pools[k]; count=pos//comp.rate
            shape=(1,count,comp.dim)
            if (data.get('attention_format') is None and torch.is_tensor(t)
                and t.layout==torch.strided and t.dtype==v.dtype
                and t.shape==(1,comp.bank.capacity,comp.dim)):
                if not bool((t[:,count:]==0).all()):
                    raise ValueError('invalid unused cache slots '+k)
                t=t[:,:count]
        if not torch.is_tensor(t) or t.shape!=shape or t.dtype!=v.dtype or t.layout!=torch.strided: raise ValueError('cache tensor mismatch '+k)
        good=(torch.isfinite(t) | torch.isneginf(t)) if k.endswith('.prev_g') else torch.isfinite(t)
        if not bool(good.all()): raise ValueError('invalid cache tensor '+k)
        normalized[k]=t
    try:
        with torch.inference_mode():
            for k,v in dst.items():
                if k in pools:
                    pools[k].bank.write(0,normalized[k])
                else:
                    v.copy_(normalized[k])
            for s in session.states.values():
                if isinstance(s,AttentionCache):
                    s.pos=pos
                    for _,c in s.compressors(): c.count,c.tail=divmod(pos,c.rate)
                    s.check_storage()
            session.pos=pos
    except BaseException:
        session.close(); raise

# The native TPU Tier-3 directory is snapshotted after synchronization. Do not
# follow symlinks or restore archive paths outside the selected cache directory.
def archive_tree(root,path,max_bytes):
    root=Path(root); total=0; count=0
    with zipfile.ZipFile(path,'w',zipfile.ZIP_STORED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or not p.is_file() or p.suffix!='.bin': continue
            if any(parent.is_symlink() for parent in p.parents if parent!=root): continue
            before=p.stat(); total+=before.st_size
            if total>max_bytes: raise RuntimeError('compiler archive exceeds configured size limit')
            # Deterministic metadata avoids duplicating unchanged cache snapshots.
            info=zipfile.ZipInfo(p.relative_to(root).as_posix()); info.external_attr=0o100600<<16
            with p.open('rb') as src,z.open(info,'w',force_zip64=True) as out: shutil.copyfileobj(src,out)
            after=p.stat()
            if (after.st_size,after.st_mtime_ns)!=(before.st_size,before.st_mtime_ns): raise RuntimeError('native cache file changed during snapshot; retry at next boundary')
            count+=1
    return count

def restore_tree(path,root,max_bytes):
    root=Path(root); root.parent.mkdir(parents=True,exist_ok=True)
    if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        raise ValueError('compiler restore requires an empty, non-symlink directory')
    with zipfile.ZipFile(path) as z:
        names=set(); total=0
        for i in z.infolist():
            p=PurePosixPath(i.filename); total+=i.file_size
            if i.is_dir() or p.is_absolute() or not p.parts or '..' in p.parts or p.as_posix()!=i.filename or '\\' in i.filename or i.filename in names or (i.external_attr>>16)&0o170000==0o120000 or total>max_bytes: raise ValueError('unsafe cache archive')
            names.add(i.filename)
        # All archive members are validated and read (including ZIP CRC) before exposing any cache files.
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage=Path(tmp)/'complete'; stage.mkdir()
            for i in z.infolist():
                destination=stage/i.filename; destination.parent.mkdir(parents=True,exist_ok=True)
                with z.open(i) as src,destination.open('wb') as out: shutil.copyfileobj(src,out)
            stage.replace(root) # atomic same-filesystem publication; existing root must be empty
    return len(names)

def progress_record(key,generated,records):
    return {'schema':1,'key':key,'generated':list(generated),'records':list(records)}

def validate_progress(data,key,ids,verified,maximum):
    if not isinstance(data,dict) or data.get('schema')!=1 or data.get('key')!=key: raise ValueError('invalid progress identity')
    g=data.get('generated'); records=data.get('records')
    if not isinstance(g,list) or not 0<len(g)<=maximum or any(type(i) is not int for i in g) or g!=list(verified[:len(g)]): raise ValueError('saved generation differs on this backend; use the original backend or a new session name')
    if not isinstance(records,list) or len(records)!=len(g): raise ValueError('invalid progress records')
    for i,(r,t) in enumerate(zip(records,g),1):
        if not isinstance(r,dict) or r.get('id')!=t or r.get('index')!=i or r.get('cache_position')!=len(ids)+i-1 or not isinstance(r.get('logprob'),(int,float)) or not math.isfinite(r['logprob']): raise ValueError('invalid progress token record')
    return g,records

def replay_progress(session,ids,generated):
    """Rebuild hardware-specific cache by verifying every previously accepted token."""
    from .cache import select_token
    for i,expected in enumerate(generated):
        chosen,_=select_token(session.run(ids if i==0 else [generated[i-1]],check_finite=False))
        if chosen!=expected: raise RuntimeError('recovery replay diverged at token '+str(i))
    if session.pos!=len(ids)+len(generated)-1: raise RuntimeError('recovery cache position mismatch')


def qualification_valid(record, key, maximum, stop, context, full_context, vocab):
    from .cache import verified_trajectory
    if not isinstance(record,dict) or record.get('portable_key')!=key: return False
    tokens=record.get('verified_ids')
    if not isinstance(tokens,(list,tuple)) or any(type(i) is not int or not 0<=i<vocab for i in tokens) or not verified_trajectory(record,maximum,stop): return False
    if not isinstance(record.get('run_id'),str) or any(type(record.get(k)) is not int or record[k]<0 for k in ('peak_allocated_bytes','peak_reserved_bytes','cache_bytes','original_checks')): return False
    if record.get('mimo_layers')!=18 or record.get('attention_layers')!=6: return False
    if full_context:
        c=record.get('trained_context')
        if not isinstance(c,dict) or c.get('context')!=context or c.get('passed') is not True: return False
    if not isinstance(record.get('timings'),list) or len(record['timings'])!=len(record['verified_ids']): return False
    for i,t in enumerate(record['timings']):
        if not isinstance(t,dict) or t.get('index')!=i or not isinstance(t.get('variant'),(list,tuple)): return False
        if any(not isinstance(t.get(k),(int,float)) or not math.isfinite(t[k]) or t[k]<0 for k in ('cached_accelerator_wall_ms','reference_accelerator_wall_ms','cached_wall_ms','reference_wall_ms')): return False
    return True

def evidence_archive(work,path,*,include_profiles=False,max_bytes=512*1024**2):
    """Atomically persist essential evidence; admit optional trace groups by budget.

    The index is always included and distinguishes omitted diagnostics from an
    empty capture. The local files are never deleted or modified.
    """
    work,path=Path(work),Path(path)
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError('invalid evidence budget')
    allowed: tuple[str, ...]=('trace.jsonl','layer-trace.jsonl','qualification.json','parity.json','result.json','benchmark.json','environment-lock.txt','pip-check.txt','setup.log','fault.log','runtime-source-hashes.json','model-artifacts.json','tpu-install-report.json','inference-install-report.json')
    state=json.loads((work/'qualification.json').read_text())['state'] if (work/'qualification.json').exists() else None
    success=('workload_passed_review_required','qualification_incomplete_or_threshold_failed','cpu_fallback_unqualified')
    allowed=tuple(n for n in allowed if (n not in ('result.json','benchmark.json') or state in success) and (n!='parity.json' or state in ('numerical_gate_passed',*success)))
    def inventory(paths):
        return [(p,p.stat()) for p in sorted(paths) if p.is_file() and not p.is_symlink() and not any(a.is_symlink() for a in p.parents if a!=work)]
    essential=inventory(work/n for n in allowed)
    selected=list(essential)
    total=sum(st.st_size for _,st in selected)
    groups: dict[str, dict[str, int | str]]={}
    def index():
        return canonical({'schema':1,'essential_files':len(essential),'groups':groups})
    # Plan all groups before opening a new archive; leave room for its index.
    for folder in ('xprof','cuda-profile','compiler-trace'):
        entries=inventory((work/folder).rglob('*')) if include_profiles else []
        size=sum(st.st_size for _,st in entries)
        groups[folder]={'files':len(entries),'bytes':size,'status':'not_requested' if not include_profiles else 'empty' if not entries else 'omitted_budget'}
    if total+len(index())>max_bytes:
        raise RuntimeError('essential diagnostics exceed configured evidence archive limit')
    if include_profiles:
        for folder,info in groups.items():
            if info['status']!='omitted_budget': continue
            entries=inventory((work/folder).rglob('*'))
            if len(entries)!=info['files'] or sum(st.st_size for _,st in entries)!=info['bytes']:
                raise RuntimeError('profile diagnostics changed during archive planning')
            info['status']='included'
            if total+int(info['bytes'])+len(index())<=max_bytes:
                selected.extend(entries); total+=int(info['bytes'])
            else:
                info['status']='omitted_budget'
    metadata=index()
    if total+len(metadata)>max_bytes:
        raise RuntimeError('diagnostic index exceeds configured evidence archive limit')
    def unchanged(p,before):
        after=p.stat()
        return (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)==(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
            tmp=Path(f.name)
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for p,before in selected:
                if p.is_symlink() or not unchanged(p,before):
                    raise RuntimeError('diagnostic changed before archive: '+p.name)
                z.write(p,p.relative_to(work).as_posix())
                if not unchanged(p,before):
                    raise RuntimeError('diagnostic changed during archive: '+p.name)
            z.writestr('evidence-index.json',metadata)
        tmp.replace(path)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    return len(selected)+1
