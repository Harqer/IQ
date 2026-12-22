"""Exercise the repository authentication stage before torch initialization."""
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from iq_runtime.config import BUCKET, Settings
from iq_runtime.persistence import identity

STAGE = Path(__file__).resolve().parents[1] / 'experiments/mamba3-csa-hca/runtime/stages/02_auth.py'


class AuthenticationStageTests(unittest.TestCase):
    def test_authorized_inference_initializes_compiler_and_persists_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / 'work'; work.mkdir()
            artifacts = root / 'artifacts'; artifacts.mkdir()
            token = root / 'token'; token.write_text('test-fixture-token')
            (work / 'environment-lock.txt').write_text('torch==2.13.0\n')
            (work / 'trace.jsonl').write_text('{}\n')
            (work / 'qualification.json').write_text('{"state":"initializing"}')
            api = Mock()
            api.whoami.return_value = {'name': 'syndicatewaah'}
            api.list_bucket_tree.return_value = []
            hf = types.ModuleType('huggingface_hub')
            hf.HfApi = Mock(return_value=api); hf.get_token = Mock()
            constants = types.ModuleType('huggingface_hub.constants')
            constants.HF_TOKEN_PATH = str(token)
            store = Mock(); store.latest.return_value = None
            events = Mock(); begin = Mock(); finish = Mock(); login = Mock()
            ns = dict(SETTINGS=Settings(backend='tpu',persist_inference=True,persist_compiler_cache=True), TARGET='tpu', WORK=work,
                      ARTIFACTS=artifacts, RUN_ID='fixture', REV='fixture-revision',
                      MODULE_HASHES={}, NOTEBOOK_EXECUTION_HASH='fixture-code',
                      BUCKET=BUCKET, DURABLE=None, Path=Path, os=os, sys=sys,
                      subprocess=subprocess, event=events, status=Mock(),
                      begin_cell=begin, finish_cell=finish, cmd=login,
                      stage=lambda _: contextlib.nullcontext(), redact=str)
            with patch.dict(sys.modules, {'huggingface_hub': hf, 'huggingface_hub.constants': constants}), \
                 patch.dict(os.environ), patch('iq_runtime.persistence.DurableStore', return_value=store):
                exec(compile(STAGE.read_bytes(), str(STAGE), 'exec'), ns)
                key = ns['COMPILER_KEY']
                self.assertRegex(key, r'^[0-9a-f]{64}$')
                self.assertEqual(os.environ['TORCH_TPU_TIER2_COMPILATION_CACHE'], 'iq-'+key[:24])
                self.assertEqual(Path(os.environ['TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT']), ns['COMPILER_ROOT'])
                self.assertTrue(ns['COMPILER_ROOT'].is_dir())
                store.latest.assert_called_once_with('compiler', key, 528*1024**2)
                args = store.publish.call_args.args
                self.assertEqual(args[:3], ('evidence', identity({'run_id':'fixture'}), 1))
                self.assertTrue(args[3].is_file())
                self.assertEqual(args[4]['boundary'], 'authentication')
                begin.assert_called_once_with('auth'); finish.assert_called_once_with('auth')
                login.assert_not_called()
                # A restarted runtime with a populated native cache must not
                # download or overwrite the existing directory.
                local=ns['COMPILER_ROOT']/'existing.bin';local.write_bytes(b'local-cache')
                store.reset_mock();events.reset_mock()
                exec(compile(STAGE.read_bytes(),str(STAGE),'exec'),ns)
                store.latest.assert_not_called();store.fetch.assert_not_called()
                self.assertEqual(local.read_bytes(),b'local-cache')
                events.assert_any_call('compiler.cache.local_reuse',key=key)

    def test_read_only_inference_never_constructs_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); token=root/'token'; token.write_text('fixture-token')
            api=Mock();api.whoami.return_value={'name':'syndicatewaah'};api.list_bucket_tree.return_value=[]
            hf=types.ModuleType('huggingface_hub');hf.HfApi=Mock(return_value=api);hf.get_token=Mock()
            constants=types.ModuleType('huggingface_hub.constants');constants.HF_TOKEN_PATH=str(token)
            ns=dict(SETTINGS=Settings(backend='tpu'),TARGET='tpu',WORK=root,ARTIFACTS=root,RUN_ID='fixture',BUCKET=BUCKET,DURABLE=None,
                    Path=Path,os=os,sys=sys,subprocess=subprocess,event=Mock(),status=Mock(),begin_cell=Mock(),finish_cell=Mock(),cmd=Mock(),stage=lambda _:contextlib.nullcontext(),redact=str)
            with patch.dict(sys.modules,{'huggingface_hub':hf,'huggingface_hub.constants':constants}),patch('iq_runtime.persistence.DurableStore') as writer:
                exec(compile(STAGE.read_bytes(),str(STAGE),'exec'),ns)
                writer.assert_not_called()
                self.assertIsNone(ns['DURABLE'])
                api.batch_bucket_files.assert_not_called()
                ns['cmd'].assert_not_called()


if __name__ == '__main__':
    unittest.main()
