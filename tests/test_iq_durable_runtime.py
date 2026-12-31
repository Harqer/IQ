"""Regression tests for the actual source paths, with no paid hardware or model downloads."""
import ast
import json
import logging
import tempfile
import unittest
from typing import Any
import zipfile
from pathlib import Path
import torch
from iq_runtime.cache import AttentionCache, fixed_ssd_chunk, INDEX_PROJECTION_ROWS
from iq_runtime.persistence import evidence_archive
from iq_runtime.profiling import TraceLoss, warm_decode_index
from tests.iq_durable_fixture import mixer, ctx


class PermanentRuntimeTests(unittest.TestCase):
    def test_required_parity_rejects_broadcast_compatible_shapes(self):
        path = Path(__file__).resolve().parents[1] / "experiments/mamba3-csa-hca/runtime/stages/08_validation.py"
        tree = ast.parse(path.read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "check_close")
        events = []
        namespace: dict[str, Any] = {"torch": torch, "PARITY_ATOL": .05, "PARITY_RTOL": .01, "event": lambda *args, **kwargs: events.append(kwargs)}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
        compare = namespace["check_close"]
        with self.assertRaisesRegex(AssertionError, "shape mismatch"):
            compare("invalid", torch.zeros(4), torch.zeros(1, 4))
        self.assertFalse(compare("optional", torch.zeros(4), torch.zeros(1, 4), required=False))
        self.assertEqual(events[-1]["reason"], "shape_mismatch")
        self.assertTrue(compare("valid", torch.zeros(1, 4), torch.zeros(1, 4)))

    def test_seed_uses_canonical_summaries_and_only_projects_each_token_once(self):
        for mode in ('csa','hca'):
            for dtype in (torch.float32,torch.bfloat16):
                for length in (1,3,4,7,8,9,37,1022):
                    with self.subTest(mode=mode,dtype=dtype,length=length):
                        torch.manual_seed(12)
                        m=mixer(2,mode)
                        x=torch.randn(1,length+2,8)*.1
                        cache=AttentionCache(m,1024,torch.device('cpu'),dtype)
                        calls=[]
                        c=m.core
                        modules=[c.compressor_kv_proj]+([c.index_kv_proj] if mode=='csa' else [])
                        with torch.inference_mode(),torch.autocast('cpu',dtype=dtype,enabled=dtype!=torch.float32):
                            query=torch.tensor([length-1]);target=torch.zeros(1,dtype=torch.long);retrieval=torch.zeros(1)
                            expected,_=m(x[:,:length],query,target,retrieval)
                            handles=[module.register_forward_hook(lambda _m,args,_out,i=i:calls.append((i,args[0].clone()))) for i,module in enumerate(modules)]
                            try: actual=cache.prefill(m,x[:,:length])
                            finally:
                                for handle in handles: handle.remove()
                            self.assertTrue(torch.equal(actual,expected))
                            for i in range(len(modules)):
                                rows=torch.cat([piece for j,piece in calls if j==i],dim=1)
                                if i==0:
                                    self.assertEqual(rows.shape[1],length)
                                    torch.testing.assert_close(rows,x[:,:length],atol=0,rtol=0)
                                else:
                                    # Canonical index geometry may append zero
                                    # padding to the completed prefix and tail,
                                    # never project a real token twice.
                                    self.assertEqual(rows.shape[1]%INDEX_PROJECTION_ROWS,0)
                                    mask=rows[0].ne(0).any(-1)
                                    torch.testing.assert_close(rows[:,mask],x[:,:length],atol=0,rtol=0)
                                    self.assertLess(rows.shape[1]-length,2*INDEX_PROJECTION_ROWS)
                            p=torch.arange(length)
                            for name,comp in cache.compressors():
                                if name=='index': expected_pool=c._index_keys(x[0,:length],p).unsqueeze(0)
                                else: expected_pool=c._compress_main(x[0,:length],p).unsqueeze(0)
                                # Reference emits an input-dtype empty tensor before the first group; cache storage is projection dtype.
                                if expected_pool.numel()==0: expected_pool=expected_pool.to(dtype)
                                torch.testing.assert_close(comp.values(),expected_pool,atol=.005 if dtype==torch.bfloat16 else 2e-6,rtol=.02)
                            for t in range(length,length+2):
                                y=cache.decode(m,x[:,t:t+1]);ref,_=m(x[:,:t+1],torch.tensor([t]),target,retrieval)
                                torch.testing.assert_close(y,ref[:,-1:],atol=.005 if dtype==torch.bfloat16 else 2e-6,rtol=.02)
                            self.assertEqual(cache.pos,length+2);self.assertEqual(cache.bytes(),cache.expected_bytes(cache.pos)); cache.check_storage()
    def test_fixed_ssd_tail_matches_unpadded_equations(self):
        torch.manual_seed(21)
        fn=ctx['parallel_chunk']
        for t in (1,2,7,8):
            b,r,n,s,p=1,2,3,4,5
            q=torch.randn(b,t,r,n,s)*.1;k=torch.randn_like(q);v=torch.randn(b,t,n,p)
            args=(q,k,v,torch.randn(b,r,n,s),torch.randn(b,n,p),torch.randn(b,n,p,s),-torch.rand(b,t,n),torch.rand(b,t,n),torch.rand(b,t,n),torch.rand(n,r,p))
            ref=fn(*args); actual=fixed_ssd_chunk(fn,8,*args)
            for a,e in zip(actual,ref):torch.testing.assert_close(a,e,atol=2e-6,rtol=2e-5)
    def test_oversized_profiles_do_not_destroy_essential_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);(work/'trace.jsonl').write_text('failure\n');(work/'qualification.json').write_text('{"state":"failed"}')
            (work/'xprof').mkdir();(work/'xprof'/'small').write_bytes(b'ok')
            (work/'compiler-trace').mkdir();large=work/'compiler-trace'/'big';large.write_bytes(b'x'*8192)
            p=work/'evidence.zip';evidence_archive(work,p,include_profiles=True,max_bytes=1024)
            with zipfile.ZipFile(p) as z:
                index=json.loads(z.read('evidence-index.json'));self.assertIn('trace.jsonl',z.namelist());self.assertEqual(index['groups']['compiler-trace']['status'],'omitted_budget');self.assertEqual(index['groups']['xprof']['status'],'included');self.assertNotIn('compiler-trace/big',z.namelist());self.assertLessEqual(sum(i.file_size for i in z.infolist()),1024)
            self.assertEqual(large.stat().st_size,8192)
            original=p.read_bytes()
            (work/'trace.jsonl').write_bytes(b'x'*8192)
            with self.assertRaisesRegex(RuntimeError,'essential diagnostics'):evidence_archive(work,p,include_profiles=True,max_bytes=1024)
            self.assertEqual(p.read_bytes(),original)
    def test_profile_variant_selection_and_loss_accounting(self):
        self.assertIsNone(warm_decode_index([{'variant':['prefill']},{'variant':[False]}],2))
        self.assertEqual(warm_decode_index([{'variant':['prefill']},{'variant':[False]},{'variant':[True]},{'variant':[False]}],4),3)
        h=TraceLoss();h.emit(logging.LogRecord('absl',logging.WARNING,'',1,'torch_tpu tracing dropped 321 events since last drain',(),None));h.emit(logging.LogRecord('absl',logging.WARNING,'',1,'other warning',(),None));self.assertEqual((h.events,h.warnings),(321,1))
    def test_rotary_padding_keeps_tensor_device(self):
        from iq_model.state.mamba3_cpu import _rotary_qk_step_cpu
        for device in ('cpu','meta'):
            q=torch.ones((1,4,2,8),device=device)
            state=torch.zeros((1,2,2),device=device)
            dt=torch.ones((1,2),device=device)
            bias=torch.zeros((4,2,8),device=device)
            a,b,angle,low=_rotary_qk_step_cpu(q,q,state,state,state,dt,bias,bias)
            self.assertEqual(a.device.type,device)
            self.assertEqual(b.device.type,device)
            self.assertEqual(angle.device.type,device)
            self.assertEqual(low.device.type,device)
            if device=='cpu':
                torch.testing.assert_close(a,q)
                torch.testing.assert_close(b,q)
                torch.testing.assert_close(angle,state)
                torch.testing.assert_close(low,state)

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
