"""Read-only lineage validation and bounded single-writer publication support."""
import re, json, hashlib, tempfile, threading, contextlib, fcntl
from pathlib import Path
from .config import BUCKET, PREFIX, FUSED_PREFIX, SCHEMA, ARCHITECTURE, TOTAL, MIN_STEP, KNOWN_MANIFEST_SHA, LEGACY_ROOT_SHA, positions
HEX=re.compile(r'[0-9a-f]{64}')

def select_fused_manifest(inventory, read, *, anchor=KNOWN_MANIFEST_SHA, anchor_step=MIN_STEP, root=LEGACY_ROOT_SHA):
    records=[]
    for p in sorted(inventory):
        if not p.startswith(FUSED_PREFIX+'/checkpoints/') or not p.endswith('.json'): continue
        m=json.loads(read(p)); h=m.get('training_sha256'); step=m.get('step'); parent=m.get('parent')
        if (m.get('schema')!=10 or type(step) is not int or not 0<step<=TOTAL or m.get('tokens_seen')!=positions(step)
                or not isinstance(h,str) or not HEX.fullmatch(h) or not isinstance(parent,str) or not HEX.fullmatch(parent)
                or p!=f'{FUSED_PREFIX}/checkpoints/{step:06d}-{h}.json' or m.get('manifest_path')!=p or m.get('path')!=p[:-5]+'.pt'):
            raise RuntimeError('Invalid checkpoint manifest: '+p)
        records.append(m)
    by_hash={m['training_sha256']:m for m in records}
    if len(by_hash)!=len(records) or anchor not in by_hash or by_hash[anchor]['step']!=anchor_step:
        raise RuntimeError('Verified checkpoint anchor missing or ambiguous')
    children={}
    for m in records:
        parent=m['parent']
        if parent in children: raise RuntimeError('Conflicting checkpoint descendants; manual recovery required')
        children[parent]=m
        if parent in by_hash and by_hash[parent]['step']>=m['step']: raise RuntimeError('Non-monotonic checkpoint ancestry')
    # All records must belong to a single chain containing the verified anchor.
    roots=[m for m in records if m['parent'] not in by_hash]
    if len(roots)!=1 or roots[0]['parent']!=root: raise RuntimeError('Disconnected checkpoint ancestry or unknown migration root')
    seen=set(); cur=roots[0]
    while cur:
        h=cur['training_sha256']
        if h in seen: raise RuntimeError('Checkpoint cycle')
        seen.add(h); best=cur; cur=children.get(h)
    if seen!=set(by_hash) or anchor not in seen or best['step']<anchor_step: raise RuntimeError('Checkpoint not descended from verified anchor')
    for version,schema in (('v3',3),('v4-gpu',4)):
        for slot in 'ab':
            p=f'{version}/manifests/{slot}.json'
            if p not in inventory: continue
            m=json.loads(read(p)); step=m.get('step'); h=m.get('training_sha256')
            if m.get('schema')!=schema or m.get('slot')!=slot or type(step) is not int or not 0<step<=TOTAL or m.get('tokens_seen')!=positions(step) or not isinstance(h,str) or not HEX.fullmatch(h): raise RuntimeError('Invalid legacy manifest: '+p)
            if step>best['step'] or (step==best['step'] and h!=best['training_sha256']): raise RuntimeError('Conflicting newer legacy branch')
    if best['path'] not in inventory: raise RuntimeError('Latest committed payload missing; no silent rollback')
    return best, records


class BucketReader:
    """Authenticated read-only checkpoint access; no optimizer or writer setup."""
    def __init__(self, api): self.api=api
    def paths(self): return {x.path:x for x in self.api.list_bucket_tree(BUCKET,recursive=True) if x.type=='file'}
    def read(self,path):
        with tempfile.TemporaryDirectory() as directory:
            dest=Path(directory)/'manifest'
            self.api.download_bucket_files(BUCKET,files=[(path,str(dest))],raise_on_missing_files=True)
            return dest.read_bytes()
    def select_inference(self,schema):
        return select_inference_manifest(self.paths(), self.read, schema)


def select_inference_manifest(inventory, read, schema):
    """No silent architecture fallback, even when a newer lineage exists."""
    if type(schema) is not int or schema not in (10,SCHEMA): raise ValueError('Unknown inference checkpoint schema')
    if schema==10: return select_fused_manifest(inventory,read)[0]
    selected,_=select_manifest(inventory,read)
    if selected['schema']!=SCHEMA:
        raise RuntimeError('No committed schema-11 checkpoint. To run the original fused model, explicitly select schema 10.')
    return selected


def select_manifest(inventory,read):
    """Resolve independent alternating lineage, with verified fused ancestry.
    Until its first committed update, the verified fused source is returned for
    explicit migration by training only. Never perform inference on that source.
    """
    fused,old=select_fused_manifest(inventory,read)
    old_hashes={m['training_sha256'] for m in old}
    records=[]
    for p in sorted(inventory):
        if not p.startswith(PREFIX+'/checkpoints/') or not p.endswith('.json'): continue
        m=json.loads(read(p)); h=m.get('training_sha256'); step=m.get('step'); parent=m.get('parent')
        if (m.get('schema')!=SCHEMA or m.get('architecture')!=ARCHITECTURE or type(step) is not int
                or not 0<step<=TOTAL or m.get('tokens_seen')!=positions(step)
                or not isinstance(h,str) or not HEX.fullmatch(h) or not isinstance(parent,str) or not HEX.fullmatch(parent)
                or p!=f'{PREFIX}/checkpoints/{step:06d}-{h}.json' or m.get('manifest_path')!=p or m.get('path')!=p[:-5]+'.pt'):
            raise RuntimeError('Invalid alternating manifest: '+p)
        records.append(m)
    if not records: return fused,[]
    by_hash={m['training_sha256']:m for m in records}
    if len(by_hash)!=len(records): raise RuntimeError('Duplicate alternating checkpoint')
    roots=[m for m in records if m['parent'] not in by_hash]
    if len(roots)!=1 or roots[0]['parent'] not in old_hashes: raise RuntimeError('Unverified alternating migration root')
    children={}
    for m in records:
        parent=m['parent']
        if parent in children: raise RuntimeError('Conflicting alternating descendants')
        children[parent]=m
        if parent in by_hash and by_hash[parent]['step']>=m['step']: raise RuntimeError('Non-monotonic alternating checkpoint ancestry')
    seen=set(); cur=roots[0]
    while cur:
        h=cur['training_sha256']
        if h in seen: raise RuntimeError('Alternating checkpoint cycle')
        seen.add(h); best=cur; cur=children.get(h)
    if len(seen)!=len(records) or best['path'] not in inventory: raise RuntimeError('Incomplete alternating checkpoint lineage')
    if best.get('source_sha256')!=roots[0]['parent'] or any(m.get('source_sha256')!=roots[0]['parent'] for m in records):
        raise RuntimeError('Alternating source identity changed')
    return best,records

@contextlib.contextmanager
def local_writer_lock(path):
    """Process/VM-local exclusivity only. Cross-VM ownership requires external coordination."""
    with open(path,'a') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e: raise RuntimeError('Another local training writer owns the lock') from e
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

class StorageBudget:
    """Serialize local writes and include all bucket files, including orphans."""
    def __init__(self,limit,inventory): self.limit=limit; self.inventory=inventory; self.lock=threading.RLock()
    def check(self,additional):
        with self.lock:
            sizes=[getattr(x,'size',None) for x in self.inventory().values()]
            if any(type(x) is not int or x<0 for x in sizes): raise RuntimeError('Bucket logical sizes unavailable; cannot admit write')
            used=sum(sizes)
            if used+additional>self.limit: raise RuntimeError(f'Bucket budget exceeded: {used}+{additional}>{self.limit}; no files deleted')
            return used
