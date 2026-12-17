"""Pure-Python selection tests: the new lineage must never overwrite or resume v10."""
import json
import unittest
from iq_runtime.config import (FUSED_PREFIX,PREFIX,SCHEMA,ARCHITECTURE,KNOWN_MANIFEST_SHA,
                               MIN_STEP,LEGACY_ROOT_SHA,ATTENTION_MODES,positions)
from iq_runtime.checkpoint import select_manifest

class LineageTests(unittest.TestCase):
    def setUp(self):
        self.files={}
        self.old=self.add(FUSED_PREFIX,10,MIN_STEP,KNOWN_MANIFEST_SHA,LEGACY_ROOT_SHA)

    def add(self,prefix,schema,step,h,parent,source=None):
        path=f'{prefix}/checkpoints/{step:06d}-{h}'
        m={'schema':schema,'step':step,'tokens_seen':positions(step),'training_sha256':h,
           'parent':parent,'path':path+'.pt','manifest_path':path+'.json'}
        if schema==SCHEMA: m.update(architecture=ARCHITECTURE,source_sha256=source)
        self.files[m['manifest_path']]=json.dumps(m).encode()
        self.files[m['path']]=b'payload'
        return m

    def select(self): return select_manifest(self.files,self.files.__getitem__)[0]
    def test_schedule(self):
        self.assertEqual(ATTENTION_MODES,{4:'csa',8:'hca',12:'csa',16:'hca',20:'csa',24:'hca'})
    def test_fresh_origin_and_resume(self):
        self.assertEqual(self.select(),self.old)
        a=self.add(PREFIX,SCHEMA,4,'1'*64,KNOWN_MANIFEST_SHA,KNOWN_MANIFEST_SHA)
        b=self.add(PREFIX,SCHEMA,8,'2'*64,a['training_sha256'],KNOWN_MANIFEST_SHA)
        self.assertEqual(self.select(),b)
        # A later fused checkpoint cannot silently change the committed donor.
        self.add(FUSED_PREFIX,10,MIN_STEP+1,'3'*64,KNOWN_MANIFEST_SHA)
        self.assertEqual(self.select(),b)
    def test_unverified_source_rejected(self):
        self.add(PREFIX,SCHEMA,4,'1'*64,'9'*64,'9'*64)
        with self.assertRaisesRegex(RuntimeError,'migration root'): self.select()
    def test_fork_rejected(self):
        self.add(PREFIX,SCHEMA,4,'1'*64,KNOWN_MANIFEST_SHA,KNOWN_MANIFEST_SHA)
        self.add(PREFIX,SCHEMA,8,'2'*64,KNOWN_MANIFEST_SHA,KNOWN_MANIFEST_SHA)
        with self.assertRaisesRegex(RuntimeError,'migration root'): self.select()
    def test_missing_payload_rejected(self):
        a=self.add(PREFIX,SCHEMA,4,'1'*64,KNOWN_MANIFEST_SHA,KNOWN_MANIFEST_SHA)
        del self.files[a['path']]
        with self.assertRaisesRegex(RuntimeError,'Incomplete alternating'): self.select()

if __name__=='__main__': unittest.main()
