"""Explicit, read-only schema routes and true legacy cache mathematics."""
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any
from unittest.mock import Mock

import torch
from iq_runtime.config import Settings, FUSED_PREFIX, PREFIX, ARCHITECTURE, SCHEMA, KNOWN_MANIFEST_SHA, LEGACY_ROOT_SHA, MIN_STEP, positions, LAYERS
from iq_runtime.checkpoint import select_inference_manifest
from iq_runtime.model import AttentionMixer, checkpoint_attention_modes, original_attention_forward
from iq_runtime.cache import AttentionCache
from tests.test_iq_alternating_attention import config, source


class InferenceCheckpointTests(unittest.TestCase):
    def test_explicit_routes_never_fallback(self):
        files={}
        def add(prefix,schema,step,h,parent):
            stem=f'{prefix}/checkpoints/{step:06d}-{h}'
            m=dict(schema=schema,step=step,tokens_seen=positions(step),training_sha256=h,parent=parent,path=stem+'.pt',manifest_path=stem+'.json')
            if schema==SCHEMA: m.update(architecture=ARCHITECTURE,source_sha256=KNOWN_MANIFEST_SHA)
            files[m['manifest_path']]=json.dumps(m).encode();files[m['path']]=b'checkpoint'
            return m
        fused=add(FUSED_PREFIX,10,MIN_STEP,KNOWN_MANIFEST_SHA,LEGACY_ROOT_SHA)
        self.assertEqual(select_inference_manifest(files,files.__getitem__,10),fused)
        with self.assertRaisesRegex(RuntimeError,'No committed schema-11'): select_inference_manifest(files,files.__getitem__,11)
        alternating=add(PREFIX,11,4,'1'*64,KNOWN_MANIFEST_SHA)
        self.assertEqual(select_inference_manifest(files,files.__getitem__,11),alternating)
        self.assertEqual(select_inference_manifest(files,files.__getitem__,10),fused)
        self.assertFalse(Settings().persist_inference)
        with self.assertRaises(ValueError): Settings(mode='train',inference_checkpoint_schema=10,publish_training=True,single_writer_confirmed=True)

    def test_schema10_weights_load_without_conversion_and_cache_parity(self):
        torch.manual_seed(42)
        donor=source(); donor['attention']['4']['hca_bias'].zero_()
        self.assertEqual(checkpoint_attention_modes(donor,mode='inference'),dict.fromkeys(LAYERS,'fused'))
        with self.assertRaises(RuntimeError): checkpoint_attention_modes(donor,mode='train')
        m=AttentionMixer(config(),'fused').eval()
        m.load_state_dict(donor['attention']['4'],strict=True)
        for k,v in m.state_dict().items(): torch.testing.assert_close(v,donor['attention']['4'][k],atol=0,rtol=0)
        x=torch.randn(1,258,8)*.1; q=torch.tensor([257]); target=torch.zeros(1,dtype=torch.long); retrieval=torch.zeros(1)
        with torch.inference_mode():
            for length in (1,3,126,258):
                short=x[:,:length]; q=torch.tensor([length-1])
                expected,_=original_attention_forward(m,short,q,target,retrieval)
                actual,_=m(short,q,target,retrieval)
                torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
            for static in (False,True):
                cache=AttentionCache(m,258,torch.device('cpu'),torch.float32)
                self.assertEqual({name for name,_ in cache.compressors()},{'csa','index','hca'})
                out=[cache.prefill(m,x[:,:126])]
                for token in x[:,126:].split(1,dim=1): out.append(cache.decode(m,token) if static else cache.forward(m,token))
                torch.testing.assert_close(torch.cat(out,1),actual,atol=2e-6,rtol=2e-5)
                self.assertEqual(cache.bytes(),cache.expected_bytes(cache.pos)); cache.check_storage()
            m.train()
            with self.assertRaisesRegex(RuntimeError,'inference-only'): m(x,q,target,retrieval)

    def test_fused_static_decode_captures_full_graph(self):
        torch.manual_seed(43)
        m=AttentionMixer(config(),'fused').eval()
        x=torch.randn(1,129,8)*.1
        with torch.inference_mode():
            eager=AttentionCache(m,256,torch.device('cpu'),torch.float32)
            captured=AttentionCache(m,256,torch.device('cpu'),torch.float32)
            eager.prefill(m,x[:,:127]);captured.prefill(m,x[:,:127])
            graph=torch.compile(captured.static_decode,backend='eager',fullgraph=True,dynamic=False)
            for token in x[:,127:].split(1,dim=1):
                torch.testing.assert_close(captured.decode(m,token,compiled=graph),eager.decode(m,token),atol=0,rtol=0)

    def test_schema10_stage_reads_weights_not_cursor_or_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); blob=root/'donor.pt'
            # No migration metadata, optimizer, datasets version, or cursor is needed.
            state=source(); state={k:state[k] for k in ('schema','config','attention','step')}
            state['tokens_seen']=positions(MIN_STEP)
            state['config'].update(foundation='fixture',foundation_revision='1'*40,tokenizer='fixture',tokenizer_revision='2'*40)
            torch.save(state,blob); h=hashlib.sha256(blob.read_bytes()).hexdigest()
            manifest=dict(schema=10,step=MIN_STEP,tokens_seen=positions(MIN_STEP),training_sha256=h,path='donor.pt')
            api=Mock()
            api.download_bucket_files.side_effect=lambda bucket,files,**kw: Path(files[0][1]).write_bytes(blob.read_bytes())
            ns: dict[str, Any]=dict(SETTINGS=Settings(inference_checkpoint_schema=10),ARTIFACTS=root,api=api,INFERENCE_MANIFEST=manifest,BUCKET='fixture',torch=torch,event=Mock(),begin_cell=Mock(),finish_cell=Mock(),stage=lambda _:contextlib.nullcontext())
            stage=Path(__file__).resolve().parents[1]/'experiments/mamba3-csa-hca/runtime/stages/04_checkpoint.py'
            exec(compile(stage.read_bytes(),str(stage),'exec'),ns)
            self.assertEqual(set(ns['state']),{'schema','config','attention'})
            self.assertNotIn('checkpoint_io',ns)
            api.batch_bucket_files.assert_not_called()
            self.assertEqual(hashlib.sha256(blob.read_bytes()).hexdigest(),h)

if __name__=='__main__': unittest.main()
