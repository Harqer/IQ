"""CPU paging regressions: exact rows, static graph, snapshots and capacity."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from iq_runtime.cache import AttentionCache, IQSession, SummaryPages, attention_staging_budget, cache_budget
from iq_runtime.model import AttentionMixer, original_attention_forward
from iq_runtime.persistence import read_session, restore_session, save_session, slots
from iq_runtime.qualification import _clone_cache
from tests.iq_durable_fixture import mixer


class SummaryPageTests(unittest.TestCase):
    @torch.inference_mode()
    def test_million_token_capacity_is_lazy_and_rows_are_lossless(self):
        # Real CSA/HCA default rates, 128-channel banks, BF16. The logical
        # capacity does not translate into resident pages before a write.
        for rate in (4, 128):
            bank = SummaryPages(1_000_000//rate, 128, torch.device("cpu"), torch.bfloat16)
            self.assertEqual(bank.bytes(), 0)
            self.assertEqual(bank.values(0).shape, (1, 0, 128))
            x = (torch.arange(1*513*128).reshape(1,513,128)%251).bfloat16()
            bank.write(0,x[:,:255])
            with self.assertRaisesRegex(ValueError,"committed boundary"):
                bank.write(256,x[:,256:257])
            with self.assertRaisesRegex(ValueError,"committed boundary"):
                bank.write(0,x[:,:1])
            original_ptr = bank.pages[0].data_ptr()
            self.assertEqual(bank.bytes(), 256*128*2)
            bank.write(255,x[:,255:257])
            self.assertEqual(bank.pages[0].data_ptr(), original_ptr)
            bank.write(257,x[:,257:])
            self.assertEqual(bank.bytes(),768*128*2)
            self.assertTrue(torch.equal(bank.values(513),x))
            self.assertEqual(bank.pages[0].data_ptr(), original_ptr)
            with self.assertRaises(ValueError):
                bank.write(bank.capacity,x[:,:1])
            self.assertTrue(torch.equal(bank.values(513),x))

    @torch.inference_mode()
    def test_partial_last_page_and_static_zero_padding(self):
        bank = SummaryPages(7, 3, torch.device("cpu"), torch.float32, page_rows=3)
        x = torch.arange(21).view(1,7,3).float()
        bank.write(0,x[:,:4])
        self.assertEqual([page.shape[1] for page in bank.pages],[3,3])
        expected=torch.cat((x[:,:4],torch.zeros(1,3,3)),1)
        torch.testing.assert_close(bank.stage(4),expected,atol=0,rtol=0)
        bank.write(4,x[:,4:])
        self.assertEqual([page.shape[1] for page in bank.pages],[3,3,1])
        self.assertEqual(bank.bytes(),7*3*4)
        torch.testing.assert_close(bank.values(7),x,atol=0,rtol=0)

    @torch.inference_mode()
    def test_static_page_crossing_preserves_dense_graph_and_reference(self):
        # The one-page control has the original fixed-capacity tensor
        # geometry. Both eager and compiled decode must match it bitwise,
        # including tied selection, overlap, local wrap and HCA emissions.
        for mode in ("csa","hca","fused"):
            for dtype in (torch.float32,torch.bfloat16):
                with self.subTest(mode=mode,dtype=dtype):
                    torch.manual_seed(19)
                    m=mixer(2,mode)
                    x=torch.randn(1,25,8)*.2
                    dense=AttentionCache(m,25,torch.device("cpu"),dtype,page_rows=64)
                    paged=AttentionCache(m,25,torch.device("cpu"),dtype,page_rows=2)
                    dynamic=AttentionCache(m,25,torch.device("cpu"),dtype,page_rows=2)
                    with torch.autocast("cpu",dtype=dtype,enabled=dtype!=torch.float32):
                        initial=paged.prefill(m,x[:,:7])
                        torch.testing.assert_close(dense.prefill(m,x[:,:7]),initial,atol=0,rtol=0)
                        torch.testing.assert_close(dynamic.prefill(m,x[:,:7]),initial,atol=0,rtol=0)
                        before=paged.bytes()
                        # Independent training attention is unchanged. The
                        # existing tolerance is the model's arithmetic contract.
                        target=torch.zeros(1,dtype=torch.long); retrieval=torch.zeros(1)
                        expected,_=original_attention_forward(m,x,torch.tensor([24]),target,retrieval)
                        captures: list[torch.fx.GraphModule] = []
                        def backend(graph, _inputs):
                            captures.append(graph)
                            return graph.forward
                        compile_case=mode=="fused" and dtype==torch.float32
                        compiled=torch.compile(paged.static_decode,backend=backend,fullgraph=True,dynamic=False) if compile_case else None
                        outputs=[initial]
                        for t in range(7,25):
                            piece=x[:,t:t+1]
                            actual=paged.decode(m,piece,compiled=compiled)
                            reference=dense.decode(m,piece)
                            torch.testing.assert_close(actual,reference,atol=0,rtol=0)
                            torch.testing.assert_close(dynamic.forward(m,piece),reference,atol=.005 if dtype==torch.bfloat16 else 2e-6,rtol=.02 if dtype==torch.bfloat16 else 2e-5)
                            paged.check_storage(); dynamic.check_storage()
                            for name,c in paged.compressors():
                                torch.testing.assert_close(c.values(),getattr(dense,name).values(),atol=0,rtol=0)
                            outputs.append(actual)
                        torch.testing.assert_close(torch.cat(outputs,1),expected,atol=.005 if dtype==torch.bfloat16 else 2e-6,rtol=.02 if dtype==torch.bfloat16 else 2e-5)
                        if compile_case:
                            # Exactly three scheduled emission variants; page
                            # growth must not cause additional captures.
                            self.assertEqual(len(captures),3)
                        self.assertGreater(paged.bytes(),before)
                        self.assertEqual(paged.bytes(),paged.expected_bytes(25))
                        with self.assertRaises(ValueError):
                            paged.decode(m,x[:,:1],compiled=compiled)

    @torch.inference_mode()
    def test_snapshots_restore_only_live_history_and_do_not_share_pages(self):
        torch.manual_seed(27)
        m=mixer(2,"fused")
        x=torch.randn(1,40,8)*.2
        cache=AttentionCache(m,1000,torch.device("cpu"),torch.float32,page_rows=2)
        cache.prefill(m,x[:,:37])
        clone=_clone_cache(cache)
        for name,c in cache.compressors():
            other=getattr(clone,name)
            self.assertEqual(len(c.bank.pages),len(other.bank.pages))
            for a,b in zip(c.bank.pages,other.bank.pages,strict=True):
                self.assertNotEqual(a.data_ptr(),b.data_ptr())
                torch.testing.assert_close(a,b,atol=0,rtol=0)
        source=SimpleNamespace(states={4:cache},capacity=40,pos=37,valid=True)
        dest_cache=AttentionCache(m,1000,torch.device("cpu"),torch.float32,page_rows=3)
        dest=SimpleNamespace(states={4:dest_cache},capacity=40,pos=0,valid=True)
        ids=list(range(37)); generated=[7]
        records=[{"id":7,"index":1,"cache_position":37,"logprob":-1.}]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"snapshot.pt"
            save_session(source,ids,generated,records,"key",path)
            data=read_session(path,"key",ids,generated,3,max_bytes=4*1024**2)
            # A snapshot is proportional to live history, not admission capacity.
            for name,c in cache.compressors():
                self.assertEqual(data["tensors"][f"4.{name}.pool"].shape[1],c.count)
            invalid=dict(data,tensors=dict(data["tensors"]))
            invalid["tensors"]["4.csa.pool"]=invalid["tensors"]["4.csa.pool"][:,:-1]
            with self.assertRaisesRegex(ValueError,"cache tensor mismatch"):
                restore_session(dest,invalid)
            self.assertEqual(dest.pos,0)
            self.assertTrue(all(not c.bank.pages for _,c in dest_cache.compressors()))
            restore_session(dest,data)
            # Legacy dense snapshot: unused suffix must be initialized zero.
            legacy={k:v for k,v in data.items() if k!="attention_format"}
            legacy["tensors"]=dict(data["tensors"])
            for name,c in cache.compressors():
                key=f"4.{name}.pool"
                legacy["tensors"][key]=torch.cat((c.values(),torch.zeros((1,c.bank.capacity-c.count,c.dim))),1)
            old_cache=AttentionCache(m,1000,torch.device("cpu"),torch.float32,page_rows=4)
            legacy_dest=SimpleNamespace(states={4:old_cache},capacity=40,pos=0,valid=True)
            assert cache.csa is not None
            legacy["tensors"]["4.csa.pool"][0,cache.csa.count,0]=1.
            with self.assertRaisesRegex(ValueError,"unused cache slots"):
                restore_session(legacy_dest,legacy)
            legacy["tensors"]["4.csa.pool"][0,cache.csa.count,0]=0.
            restore_session(legacy_dest,legacy)
            for (a,v),(b,w) in zip(slots(source),slots(legacy_dest),strict=True):
                self.assertEqual(a,b)
                torch.testing.assert_close(v,w,atol=0,rtol=0)
        self.assertEqual(dest.pos,37)
        for (a,v),(b,w) in zip(slots(source),slots(dest),strict=True):
            self.assertEqual(a,b)
            torch.testing.assert_close(v,w,atol=0,rtol=0)
        for t in range(37,40):
            torch.testing.assert_close(cache.decode(m,x[:,t:t+1]),dest_cache.decode(m,x[:,t:t+1]),atol=0,rtol=0)
            dest_cache.check_storage()

    @torch.inference_mode()
    def test_session_admission_resident_bytes_and_staging_bound(self):
        torch.manual_seed(61)
        blocks=[]
        for i,mode in ((4,"csa"),(8,"hca")):
            b=torch.nn.Module()
            setattr(b,"i",i)
            cfg=dataclasses.replace(mixer().core.config,max_position_embeddings=4096,hca_compress_rate=128)
            b.mixer=AttentionMixer(cfg,mode).eval()
            for name,value in (("norm_weight",torch.ones(8)),("norm2_weight",torch.ones(8)),
                               ("mlp_fc1_weight",torch.randn(16,8)*.1),("mlp_fc2_weight",torch.randn(8,8)*.1)):
                b.register_buffer(name,value)
            blocks.append(b)
        model=SimpleNamespace(blocks=blocks,embedding=torch.randn(32,8)*.1,
                              head=torch.randn(32,8)*.1,final_norm=torch.ones(8))
        session=IQSession(model,4096,torch.device("cpu"),torch.float32,None,None,{4,8},static_decode=True)
        try:
            initial=session.bytes()
            self.assertEqual(session.allocated_bytes,cache_budget(model,4096,torch.float32,{4,8}))
            self.assertEqual(attention_staging_budget(model,4096,torch.float32,{4,8}),2*1024*4*4)
            self.assertLess(initial,session.allocated_bytes)
            session.run([1,2,3,4,5,6,7])
            resident=session.bytes()
            self.assertEqual(resident-initial,2*256*4*4)
            session.run([8])
            self.assertEqual(session.bytes(),resident)
            session.check_storage()
            self.assertTrue(all(c.pool is None for state in session.states.values() for _,c in state.compressors()))
        finally:
            session.close()
        self.assertEqual(session.bytes(),0)

    @torch.inference_mode()
    def test_production_width_banks_and_rates(self):
        # Real compressed-attention widths/rates, sparse selection and local
        # ring. Reduced hidden projection width keeps this a CPU operator
        # regression rather than claiming checkpoint inference.
        torch.manual_seed(32)
        cfg=dataclasses.replace(mixer().core.config,hidden_size=64,num_attention_heads=64,
            head_dim=128,index_n_heads=64,index_head_dim=128,partial_rotary_dim=64,
            q_lora_rank=64,o_groups=8,o_lora_rank=32,sliding_window=128,
            hca_compress_rate=128,index_topk=32)
        m=AttentionMixer(cfg,"fused").eval()
        x=torch.randn(1,258,64)*.1
        with torch.autocast("cpu",dtype=torch.bfloat16):
            paged=AttentionCache(m,512,torch.device("cpu"),torch.bfloat16,page_rows=16)
            dense=AttentionCache(m,512,torch.device("cpu"),torch.bfloat16,page_rows=512)
            torch.testing.assert_close(paged.prefill(m,x[:,:255]),dense.prefill(m,x[:,:255]),atol=0,rtol=0)
            for t in range(255,258):
                torch.testing.assert_close(paged.decode(m,x[:,t:t+1]),dense.decode(m,x[:,t:t+1]),atol=0,rtol=0)
            for name,comp in paged.compressors():
                torch.testing.assert_close(comp.values(),getattr(dense,name).values(),atol=0,rtol=0)
            paged.check_storage()
            self.assertLess(paged.bytes(),dense.bytes())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
