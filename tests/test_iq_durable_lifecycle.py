"""Test the real launcher and dispatch stage without TPU allocation."""
import contextlib
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from iq_runtime.backend import select_backend
from iq_runtime.config import Settings

RUNTIME=Path(__file__).resolve().parents[1]/'experiments/mamba3-csa-hca/runtime'
spec=importlib.util.spec_from_file_location('iq_test_launcher',RUNTIME/'launcher.py')
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LifecycleTests(unittest.TestCase):
    def test_explicit_tpu_preserves_original_error(self):
        error=RuntimeError('TPU is already in use by process with pid 15933')
        probe=Mock(side_effect=error); report=Mock()
        with self.assertRaises(RuntimeError) as caught:
            select_backend(Settings(backend='tpu',allow_cpu_int8=False),True,True,probe,report)
        self.assertIs(caught.exception,error)
        probe.assert_called_once_with('tpu')
        report.assert_called_once_with('tpu',error)

    def test_inference_dispatch_records_ready_not_qualified(self):
        status=Mock(); event=Mock(); finish=Mock()
        ns=dict(SETTINGS=Settings(backend='tpu'),TARGET='tpu',manifest={'step':1053},
                REV='test-revision',device='tpu:0',status=status,event=event,
                begin_cell=Mock(),finish_cell=finish,stage=lambda _:contextlib.nullcontext())
        stage=RUNTIME/'stages/07_dispatch.py'
        exec(compile(stage.read_bytes(),str(stage),'exec'),ns)
        status.assert_called_once_with('initialized',checkpoint_step=1053,revision='test-revision',device='tpu:0')
        event.assert_called_once_with('inference.ready',checkpoint_step=1053,revision='test-revision',device='tpu:0')
        finish.assert_called_once_with('dispatch')

    def test_cli_runs_canonical_stages_and_never_generates_after_failed_gate(self):
        with patch.dict(sys.modules),patch.object(launcher,'IQRun') as cls,patch.object(sys,'path',sys.path.copy()):
            sys.modules.pop('torch',None); sys.modules.pop('torch_tpu',None)
            run=cls.return_value; run.revision='test-revision'
            launcher.main(['--prompt','Test','--max-new-tokens','4'])
            cfg=cls.call_args.args[0]
            self.assertEqual((cfg.backend,cfg.allow_cpu_int8,cfg.prompt,cfg.max_new_tokens),('auto',False,'Test',4))
            self.assertEqual([c[0] for c in run.method_calls],['initialize','qualify','generate'])
            run.reset_mock(); run.qualify.side_effect=RuntimeError('parity failed')
            with self.assertRaisesRegex(RuntimeError,'parity failed'): launcher.main([])
            run.generate.assert_not_called()

    def test_cli_rejects_preloaded_torch(self):
        with patch.dict(sys.modules,{'torch':Mock()}),patch.object(launcher,'IQRun') as cls:
            with self.assertRaisesRegex(RuntimeError,'fresh Python process'):launcher.main([])
            cls.assert_not_called()


if __name__=='__main__':unittest.main()
