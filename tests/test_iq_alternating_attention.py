"""Independent attention, causal/cache/gradient and strict warm-start tests."""
import dataclasses
import unittest
import torch
from iq_runtime.config import ATTENTION_MODES, ARCHITECTURE
from iq_runtime.model import AttentionMixer, migrate_fused_attention, original_attention_forward
from iq_runtime.cache import AttentionCache
from iq_runtime.training import start_recalibration, fresh_recalibration_optimizer, restore_optimizer, optimizer_steps
from iq_runtime.persistence import slots, restore_session
from types import SimpleNamespace
from iq_model.attention.compressed import CompressedContextConfig

def config():
    return CompressedContextConfig(hidden_size=8,num_attention_heads=2,head_dim=4,q_lora_rank=8,
        partial_rotary_dim=4,max_position_embeddings=512,sliding_window=7,csa_compress_rate=4,
        hca_compress_rate=128,o_groups=1,o_lora_rank=4,index_n_heads=2,index_head_dim=4,index_topk=2)

def source():
    cfg=config(); attention={}
    for i in ATTENTION_MODES:
        csa=AttentionMixer(cfg,'csa'); hca=AttentionMixer(cfg,'hca')
        maps=dict(csa.state_dict())
        for dst,src in {'hca_kv.weight':'core.compressor_kv_proj.weight',
                        'hca_gate.weight':'core.compressor_gate_proj.weight',
                        'hca_bias':'core.compressor_position_bias',
                        'hca_norm.weight':'core.compressor_kv_norm.weight'}.items():
            maps[dst]=hca.state_dict()[src]+i
        attention[str(i)]=maps
    return {'schema':10,'config':{'attention_config':{str(i):dataclasses.asdict(cfg) for i in ATTENTION_MODES}},
            'attention':attention,'step':1053,'cursor':{'stream':{},'buffer':[]},'migration':{'seed':10},
            'optimizer':{'param_groups':[{'lr':.001,'betas':(.9,.999),'eps':1e-8,'weight_decay':.01}],'state':{}}}

class AlternatingTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(12)
    def test_migration_exact_tensor_identity_and_reset(self):
        donor=source(); cfg,mapped=migrate_fused_attention(donor)
        self.assertEqual(cfg['architecture'],ARCHITECTURE)
        self.assertNotIn('architecture',donor['config'])
        for i,mode in ATTENTION_MODES.items():
            m=AttentionMixer(config(),mode)
            m.load_state_dict(mapped[str(i)],strict=True)
            self.assertEqual(set(mapped[str(i)]),set(m.state_dict()))
            for k in ('core.q_a_proj.weight','core.kv_proj.weight','core.output.weight','core.sinks'):
                self.assertIs(mapped[str(i)][k],donor['attention'][str(i)][k])
            if mode=='hca':
                self.assertIs(mapped[str(i)]['core.compressor_kv_proj.weight'],donor['attention'][str(i)]['hca_kv.weight'])
                self.assertFalse(any('index_' in k for k in mapped[str(i)]))
            else:
                self.assertFalse(any(k.startswith('hca_') for k in mapped[str(i)]))
        state,root=start_recalibration(donor,{'schema':10,'training_sha256':'a'*64})
        self.assertEqual((state['step'],root['step'],state['optimizer_updates']),(0,0,0))
        self.assertNotIn('optimizer',state)
        opt=fresh_recalibration_optimizer(AttentionMixer(config(),'csa'),state,torch.device('cpu'))
        self.assertEqual(len(opt.state),0)
        self.assertEqual(state['cursor'],donor['cursor'])
    def test_missing_parameter_rejected(self):
        donor=source()
        del donor['attention']['8']['hca_kv.weight']
        with self.assertRaisesRegex(RuntimeError,'Incompatible fused parameter'): migrate_fused_attention(donor)
    def test_actual_separate_forward_cache_and_causality(self):
        for mode in ('csa','hca'):
            m=AttentionMixer(config(),mode).eval()
            x=torch.randn(1,258,8)*.1
            q=torch.tensor([257]); target=torch.zeros(1,dtype=torch.long); retrieval=torch.zeros(1)
            with torch.inference_mode():
                ref,_=original_attention_forward(m,x,q,target,retrieval)
                full,_=m(x,q,target,retrieval)
                torch.testing.assert_close(full,ref,atol=2e-6,rtol=2e-5)
                cache=AttentionCache(m,258,torch.device('cpu'),torch.float32)
                self.assertEqual({name for name,_ in cache.compressors()},{'csa','index'} if mode=='csa' else {'hca'})
                seeded=cache.prefill(m,x[:,:126])
                torch.testing.assert_close(seeded,full[:,:126],atol=2e-6,rtol=2e-5)
                out=[seeded]
                for token in x[:,126:].split(1,dim=1): out.append(cache.decode(m,token))
                torch.testing.assert_close(torch.cat(out,1),full,atol=2e-6,rtol=2e-5)
                self.assertEqual(cache.pos,258)
                # Perturb the unseen suffix: causal prefix cannot change.
                altered=x.clone(); altered[:,126:]+=1
                changed,_=m(altered,q,target,retrieval)
                torch.testing.assert_close(changed[:,:126],full[:,:126],atol=2e-6,rtol=2e-5)
    def test_cache_serialization_for_each_layer_mode(self):
        for mode in ('csa','hca'):
            m=AttentionMixer(config(),mode).eval()
            cache=AttentionCache(m,256,torch.device('cpu'),torch.float32)
            x=torch.randn(1,129,8)*.1
            with torch.inference_mode(): cache.prefill(m,x)
            src=SimpleNamespace(states={4:cache},capacity=256,pos=129,valid=True)
            fresh=AttentionCache(m,256,torch.device('cpu'),torch.float32)
            dest=SimpleNamespace(states={4:fresh},capacity=256,pos=0,valid=True)
            data={'capacity':256,'position':129,'tensors':{k:t.clone() for k,t in slots(src)}}
            restore_session(dest,data)
            self.assertEqual(dest.pos,129)
            self.assertEqual({name for name,_ in fresh.compressors()},{'csa','index'} if mode=='csa' else {'hca'})
            with torch.inference_mode():
                y=torch.randn(1,1,8)*.1
                torch.testing.assert_close(cache.decode(m,y),fresh.decode(m,y),atol=0,rtol=0)
    def test_fresh_optimizer_update_and_resume(self):
        state,_=start_recalibration(source(),{'schema':10,'training_sha256':'a'*64})
        model=torch.nn.ModuleList([AttentionMixer(config(),mode) for mode in ('csa','hca')])
        opt=fresh_recalibration_optimizer(model,state,torch.device('cpu'))
        x=torch.randn(2,256,8); q=torch.tensor([254,254]); target=torch.tensor([0,1]); r=torch.tensor([0.,1.])
        loss=0
        for m in model:
            y,aux=m(x,q,target,r);loss=loss+y.square().mean()+.02*aux.mean()
        loss.backward(); opt.step()
        self.assertEqual(set(optimizer_steps(opt)),{1})
        state.update(step=2,optimizer_updates=1,optimizer=opt.state_dict())
        restored=restore_optimizer(model,state,torch.device('cpu'))
        self.assertEqual(set(optimizer_steps(restored)),{1})
        with self.assertRaises(RuntimeError): fresh_recalibration_optimizer(model,state,torch.device('cpu'))
        for p in model.parameters():
            torch.testing.assert_close(restored.state[p]['exp_avg'],opt.state[p]['exp_avg'],atol=0,rtol=0)
    def test_training_gradients(self):
        for mode in ('csa','hca'):
            m=AttentionMixer(config(),mode).train()
            x=torch.randn(2,256,8)*.1
            y,aux=m(x,torch.tensor([254,254]),torch.tensor([0,1]),torch.tensor([0.,1.]))
            loss=y.square().mean()+aux.mean()*.02; loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters()))

if __name__=='__main__': unittest.main()
