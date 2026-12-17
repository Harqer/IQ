"""Regression tests for the real prefill observation and mandatory live gate."""
import ast
from pathlib import Path
import types
import unittest
from unittest.mock import Mock

import torch
from torch import nn
from iq_runtime.cache import IQSession
from tests.iq_durable_fixture import mixer


class PrefillTests(unittest.TestCase):
    @torch.inference_mode()
    def test_observer_receives_production_tensors_without_changing_result(self):
        torch.manual_seed(42)
        blocks=[]
        for i in (4,8):
            att=nn.Module(); att.i=i; att.mixer=mixer(2,'csa' if i==4 else 'hca')
            for name,value in [('norm_weight',torch.ones(8)),('norm2_weight',torch.ones(8)),('mlp_fc1_weight',torch.randn(16,8)*.1),('mlp_fc2_weight',torch.randn(8,8)*.1)]:
                att.register_buffer(name,value)
            blocks.append(att)
        model=types.SimpleNamespace(blocks=blocks,embedding=torch.randn(32,8)*.1,head=torch.randn(32,8)*.1,final_norm=torch.ones(8))
        def new(): return IQSession(model,32,torch.device('cpu'),torch.float32,None,None,[4,8])
        a,b=new(),new(); seen=[]; ids=[1,2,3,4,5,6,7]
        try:
            expected=a.run(ids)
            actual=b.run(ids,prefill_observer=lambda block,x,y:seen.append((block.i,x.clone(),y.clone())))
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            self.assertEqual([i for i,_,_ in seen],[4,8])
            torch.testing.assert_close(seen[0][1],model.embedding[torch.tensor([ids])])
            torch.testing.assert_close(seen[0][2],seen[1][1],atol=0,rtol=0)
            self.assertEqual(b.pos,len(ids))
            with self.assertRaisesRegex(ValueError,'fresh dense session'):
                b.run([8],prefill_observer=lambda *a:None)
        finally: a.close(); b.close()

    def test_live_gate_keeps_failure_after_same_input_diagnostics(self):
        path=Path(__file__).resolve().parents[1]/'experiments/mamba3-csa-hca/runtime/stages/08_validation.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='qualify_live_prefill')
        gate_error=AssertionError('live_prefill parity failed')
        live,diag=Mock(),Mock(); live.run.return_value=torch.tensor([0.,1.])
        class Block:
            i=4
            def __call__(self,x,*args):return x+1,None
        x=torch.zeros(1,2,3)
        def diagnostic(ids,prefill_observer):
            prefill_observer(Block(),x,x+2)
            return live.run.return_value
        diag.run.side_effect=diagnostic
        def check(label,a,b,**kwargs):
            if kwargs.get('required',True):raise gate_error
            if label=='prefill_diagnostic_replay_vs_live':
                torch.testing.assert_close(a,b)
            else:
                self.assertEqual(label,'prefill_block_4_same_input')
                torch.testing.assert_close(a,x+2);torch.testing.assert_close(b,x+1)
            return False
        ns=dict(TARGET="cpu",policy={"mamba_prefill_compile_backend":None},make_session=Mock(side_effect=[live,diag]),ids=[1,2],MAX_NEW_TOKENS=1,device=torch.device('cpu'),torch=torch,reference_logits=lambda _:torch.tensor([1.,0.]),check_close=Mock(side_effect=check),event=Mock(),redact=str)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),ns)
        with self.assertRaises(AssertionError) as caught:ns['qualify_live_prefill']()
        self.assertIs(caught.exception,gate_error)
        self.assertEqual(ns['check_close'].call_count,3)
        live.close.assert_called();diag.close.assert_called_once()

if __name__=='__main__': unittest.main()
