"""CPU paging regressions: exact rows, static graph, snapshots and capacity."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from iq_runtime.cache import AttentionCache, CompressorCache, PagedAttentionKernels, IQSession, SummaryPages, attention_page_workspace_budget, cache_budget, paged_csa_selection, paged_attention_values, fused_attention_values, merge_softmax_normalizer, rounded_attention_weights, page_attention_scores, canonical_index_projection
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
    def test_partial_last_page_and_live_views(self):
        bank = SummaryPages(7, 3, torch.device("cpu"), torch.float32, page_rows=3)
        x = torch.arange(21).view(1,7,3).float()
        bank.write(0,x[:,:4])
        self.assertEqual([page.shape[1] for page in bank.pages],[3,3])
        self.assertEqual([(start,n) for start,_,n in bank.live_pages()],[(0,3),(3,1)])
        for start,page,n in bank.live_pages():
            torch.testing.assert_close(page[:,:n],x[:,start:start+n],atol=0,rtol=0)
        bank.write(4,x[:,4:])
        self.assertEqual([page.shape[1] for page in bank.pages],[3,3,1])
        self.assertEqual(bank.bytes(),7*3*4)
        torch.testing.assert_close(bank.values(7),x,atol=0,rtol=0)

    @torch.inference_mode()
    def test_static_page_crossing_preserves_dense_graph_and_reference(self):
        # Different physical page layouts use the same bounded arithmetic
        # tile geometry. Both eager and compiled decode must match bitwise,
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
                        compiled=PagedAttentionKernels(backend) if compile_case else None
                        outputs=[initial]
                        for t in range(7,25):
                            piece=x[:,t:t+1]
                            with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")):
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
                            # Tensor graph capture is covered separately
                            # across multiple canonical page boundaries.
                            self.assertGreaterEqual(len(captures),3)
                        self.assertGreater(paged.bytes(),before)
                        self.assertEqual(paged.bytes(),paged.expected_bytes(25))
                        with self.assertRaises(ValueError):
                            paged.decode(m,x[:,:1],compiled=compiled)

    @torch.inference_mode()
    def test_cross_tile_csa_global_ties_and_causal_masks(self):
        # Independent Python lexicographic oracle, including ties straddling
        # canonical tile boundaries and queries with fewer than top-k rows.
        for dtype in (torch.float32,torch.bfloat16):
            n,dim=771,128
            csa=CompressorCache(4,dim,4*1000,torch.device("cpu"),dtype,True)
            index=CompressorCache(4,dim,4*1000,torch.device("cpu"),dtype,True,page_rows=71)
            keys=torch.zeros((1,n,dim),dtype=dtype)
            keys[0,:,0]=torch.arange(n)%11
            values=torch.zeros_like(keys)
            values[0,:,0]=(torch.arange(n)//128).to(dtype)
            values[0,:,1]=(torch.arange(n)%128).to(dtype)
            csa.bank.write(0,values); csa.count=n
            index.bank.write(0,keys); index.count=n
            iq=torch.zeros((1,5,64,dim),dtype=dtype); iq[...,0]=1
            iw=torch.full((1,5,64),.125)
            p=torch.tensor([2,15,1027,2051,4*n-1])
            for k in (17,512):
                with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")):
                    chosen,valid=paged_csa_selection(csa,index,iq,iw,p,k)
                for t,position in enumerate(p.tolist()):
                    visible=(position+1)//4
                    expected=sorted(sorted(range(visible),key=lambda j:(-(j%11),j))[:k])
                    actual=chosen[0,t,valid[0,t]]
                    torch.testing.assert_close(actual,values[0,expected],atol=0,rtol=0)

    @torch.inference_mode()
    def test_one_hca_tile_preserves_dense_probability_rounding(self):
        # Two-stage normalization used to flip BF16 probabilities. In the
        # 24-layer seed-4 replay this changed the greedy token at 512.
        rng = torch.Generator().manual_seed(2)
        q = torch.randn(1, 128, 4, 8, generator=rng).bfloat16()
        keys = torch.randn(1, 128, 8, generator=rng).bfloat16()
        history = torch.randn(1, 4, 8, generator=rng).bfloat16()
        sinks = torch.randn(4, generator=rng)
        p = torch.arange(384, 512)
        hca = CompressorCache(128, 8, 512, q.device, q.dtype, False, page_rows=3)
        hca.bank.write(0, history)
        hca.count = 4
        selected = q[:, :, :0]
        mask = (torch.arange(4) < (p[:, None]+1)//128)[None, :, None, :]
        dense = fused_attention_values(q, keys, selected, history, None,
                                       mask[..., :0], mask, sinks, 8**-.5)
        with patch.object(SummaryPages, "values", side_effect=AssertionError("dense bank")):
            actual = paged_attention_values(q, keys, selected, hca, p, None,
                                            mask[..., :0], sinks, 8**-.5)
        torch.testing.assert_close(actual, dense, atol=0, rtol=0)

    @torch.inference_mode()
    def test_hca_global_softmax_and_probability_rounding(self):
        # Three real 256-row tiles, nontrivial physical layout, partial live
        # tail, all-masked HCA, large logits, and production head geometry.
        torch.manual_seed(73)
        for dtype in (torch.float32,torch.bfloat16):
            n,dim,heads=553,128,64
            hca=CompressorCache(128,dim,128*1000,torch.device("cpu"),dtype,False,page_rows=117)
            history=(torch.randn(1,n,dim)*.5).to(dtype)
            hca.bank.write(0,history); hca.count=n
            q=(torch.randn(1,3,heads,dim)*2).to(dtype)
            local=(torch.randn(1,13,dim)*.5).to(dtype)
            selected=(torch.randn(1,3,7,dim)*.5).to(dtype)
            p=torch.tensor([0,128*257-1,128*n-1])
            lm=torch.ones(1,3,1,13,dtype=torch.bool); lm[:,0]=False
            cm=torch.ones(1,3,1,7,dtype=torch.bool); cm[:,0]=False
            hm=(torch.arange(n)<(p[:,None]+1)//128)[None,:,None,:]
            sinks=torch.linspace(-10,10,heads)
            scale=dim**-.5
            score_lengths=[]
            def score_fn(q,page,scale):
                score_lengths.append(page.shape[1])
                return page_attention_scores(q,page,scale)
            with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")), patch("iq_runtime.cache.torch.cat",side_effect=AssertionError("history scalar concatenation")):
                actual=paged_attention_values(q,local,selected,hca,p,lm,cm,sinks,scale,score_fn=score_fn)
            self.assertEqual(score_lengths,[13]+[256]*6)
            dense=fused_attention_values(q,local,selected,history,lm,cm,hm,sinks,scale)
            # Separate real-valued oracle; round probabilities at the same
            # explicit boundary as the training contract, then sum in FP64.
            sl=(q.double().unsqueeze(-2)*local.double()[:,None,None]).sum(-1)*scale
            sc=(q.double().unsqueeze(-2)*selected.double()[:,:,None]).sum(-1)*scale
            sh=(q.double().unsqueeze(-2)*history.double()[:,None,None]).sum(-1)*scale
            logits=torch.cat((sl.masked_fill(~lm,-torch.inf),sc.masked_fill(~cm,-torch.inf),
                sh.masked_fill(~hm,-torch.inf),sinks.double()[None,None,:,None].expand(1,3,-1,1)),-1)
            weights=logits.softmax(-1).to(dtype).double()
            oracle=((weights[...,:13,None]*local.double()[:,None,None]).sum(-2)
                +(weights[...,13:20,None]*selected.double()[:,:,None]).sum(-2)
                +(weights[...,20:-1,None]*history.double()[:,None,None]).sum(-2)).to(dtype)
            for ref in (dense,oracle):
                torch.testing.assert_close(actual,ref,atol=.005 if dtype==torch.bfloat16 else 2e-6,rtol=.02 if dtype==torch.bfloat16 else 2e-5)
            torch.testing.assert_close(actual[:,0],torch.zeros_like(actual[:,0]),atol=0,rtol=0)

    @torch.inference_mode()
    def test_online_normalizer_extreme_logits_and_rounding_boundary(self):
        # Include a maximum that increases late, an all-masked tile, and
        # finite sink-only queries. Check against independent double softmax.
        scores=torch.tensor([[-1000.,-torch.inf,-1001.,1000.,999.,-torch.inf],
                             [-torch.inf,-torch.inf,-torch.inf,-torch.inf,-torch.inf,-torch.inf],
                             [-2.5,-2.7,-2.1,-3.,-8.,.125]])
        sink=torch.tensor([[-900.],[2.],[-.25]])
        maximum=sink; total=torch.ones_like(sink); correction=torch.zeros_like(sink)
        for tile in scores.split(2,-1):
            maximum,total,correction=merge_softmax_normalizer(maximum,total,correction,tile)
        dense=torch.cat((scores,sink),-1).double()
        ref_max=dense.amax(-1,keepdim=True)
        ref_mass=(dense-ref_max).exp().sum(-1,keepdim=True)
        torch.testing.assert_close(maximum.double(),ref_max,atol=0,rtol=0)
        torch.testing.assert_close(total.double(),ref_mass,atol=0,rtol=2e-7)
        actual=rounded_attention_weights(scores,maximum,total.reciprocal(),torch.bfloat16)
        oracle=dense.softmax(-1)[...,:-1].bfloat16()
        torch.testing.assert_close(actual,oracle,atol=0,rtol=0)
        # Normalized probability rounding is not interchangeable with
        # rounding unnormalized exponentials then dividing by the mass.
        early=((scores-maximum).exp().bfloat16().float()/total)
        self.assertFalse(torch.equal(actual.float(),early))
        self.assertTrue(bool(torch.isfinite(actual).all()))

    @torch.inference_mode()
    def test_index_projection_is_partition_invariant(self):
        torch.manual_seed(127)
        projection=torch.nn.Linear(64,32,bias=False)
        x=torch.randn(1,67,64)
        full=canonical_index_projection(projection,x,fp32=True)
        for size in (1,3,7,8,19,64):
            streamed=torch.cat([canonical_index_projection(projection,piece,fp32=True)
                                for piece in x.split(size,dim=1)],dim=1)
            torch.testing.assert_close(streamed,full,atol=0,rtol=0)
        expected=(x.double()@projection.weight.double().T).float()
        torch.testing.assert_close(full,expected,atol=2e-6,rtol=2e-5)

    @torch.inference_mode()
    def test_streamed_attention_prefix_preserves_causal_compressor_state(self):
        torch.manual_seed(53)
        for mode in ("csa","hca","fused"):
            for dtype in (torch.float32,torch.bfloat16):
                m=mixer(2,mode)
                x=torch.randn(1,267,8)*.1
                dense=AttentionCache(m,267,torch.device("cpu"),dtype)
                stream=AttentionCache(m,267,torch.device("cpu"),dtype,page_rows=3)
                with torch.autocast("cpu",dtype=dtype,enabled=dtype!=torch.float32):
                    expected=dense.prefill(m,x[:,:266])
                    outputs=[]
                    with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")), patch.object(AttentionCache,"prefill",side_effect=AssertionError("dense prefix")):
                        # Deliberately break compression and sliding-window
                        # boundaries. Neither future group nor tail is visible early.
                        for piece in x[:,:266].split(19,dim=1):
                            outputs.append(stream.prefill_chunk(m,piece))
                            stream.check_storage()
                    atol=.005 if dtype==torch.bfloat16 else 2e-6
                    rtol=.02 if dtype==torch.bfloat16 else 2e-5
                    torch.testing.assert_close(torch.cat(outputs,1),expected,atol=atol,rtol=rtol)
                    for name,comp in stream.compressors():
                        ref=getattr(dense,name)
                        self.assertEqual((comp.count,comp.tail),(ref.count,ref.tail))
                        torch.testing.assert_close(comp.values(),ref.values(),atol=atol,rtol=rtol)
                    torch.testing.assert_close(stream.decode(m,x[:,266:]),dense.decode(m,x[:,266:]),atol=atol,rtol=rtol)
                    stream.check_storage()

    @torch.inference_mode()
    def test_million_token_resident_page_scan(self):
        # Real compressed-bank geometry at one million logical tokens. No
        # language-model prefill, checkpoint or accelerator is involved.
        dtype=torch.bfloat16
        device=torch.device("cpu")
        capacity,dim,heads,k=1_000_000,128,64,512
        csa=CompressorCache(4,dim,capacity,device,dtype,True)
        index=CompressorCache(4,dim,capacity,device,dtype,True)
        for start in range(0,capacity//4,256):
            rows=torch.arange(start,min(start+256,capacity//4))
            values=torch.zeros(1,rows.numel(),dim,dtype=dtype)
            values[0,:,0]=rows%128
            values[0,:,1]=(rows//128)%128
            values[0,:,2]=rows//16384
            scores=torch.zeros_like(values); scores[0,:,0]=rows%11
            csa.bank.write(start,values); index.bank.write(start,scores)
        csa.count=index.count=capacity//4
        iq=torch.zeros(1,1,heads,dim,dtype=dtype); iq[...,0]=1
        iw=torch.full((1,1,heads),.125)
        p=torch.tensor([capacity-1])
        with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")):
            selected,valid=paged_csa_selection(csa,index,iq,iw,p,k)
        ids=selected[0,0,:,0].long()+128*selected[0,0,:,1].long()+16384*selected[0,0,:,2].long()
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(ids,torch.arange(10,10+11*k,11),atol=0,rtol=0)
        self.assertEqual(csa.bank.bytes()+index.bank.bytes(),2*(capacity//4)*dim*2)
        # Independent uniform-logit oracle including the attention sink and
        # exact BF16 weight rounding, with 31 resident HCA tiles.
        hca=CompressorCache(128,dim,capacity,device,dtype,False)
        hca.count=capacity//128
        for start in range(0,hca.count,256):
            hca.bank.write(start,torch.ones(1,min(256,hca.count-start),dim,dtype=dtype))
        local=torch.zeros(1,128,dim,dtype=dtype)
        selected=torch.ones(1,1,k,dim,dtype=dtype)
        q=torch.zeros(1,1,heads,dim,dtype=dtype)
        with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")):
            actual=paged_attention_values(q,local,selected,hca,p,None,valid[:,:,None,:],torch.zeros(heads),dim**-.5)
        weight=torch.tensor(1/(128+k+hca.count+1)).to(dtype).float()
        expected=(weight*(k+hca.count)).to(dtype).expand_as(actual)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    @torch.inference_mode()
    def test_page_kernel_capture_count_independent_of_live_history(self):
        # Use actual physical production pages with a partially occupied
        # final page. The same three fixed-shape kernels must be reused.
        torch.manual_seed(75)
        captures: list[torch.fx.GraphModule]=[]
        def backend(graph,_inputs):
            captures.append(graph)
            return graph.forward
        kernels=PagedAttentionKernels(backend)
        q=torch.randn(1,1,64,128)
        iw=torch.randn(1,1,64)
        weights=torch.rand(1,1,64,256)
        bank=SummaryPages(2048,128,torch.device("cpu"),torch.float32)
        for count in (1,256,257,513,1025):
            bank.write(bank.used,torch.randn(1,count-bank.used,128))
            for start,page,n in bank.attention_pages():
                assert page.shape[1]==256
                self.assertEqual(page.data_ptr(),bank.pages[start//256].data_ptr())
                kernels.index_scores(q,iw,page)
                kernels.scores(q,page,128**-.5)
                kernels.value_sum(weights,page)
            self.assertEqual(len(captures),3)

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
            with patch.object(SummaryPages,"values",side_effect=AssertionError("dense history read")):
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
    def test_session_admission_resident_bytes_and_page_workspace(self):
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
            # A CSA layer's transient workspace is independent of admission
            # capacity after top-k saturation; the two-pass HCA normalizer
            # removes even history-sized scalar logits.
            self.assertEqual(attention_page_workspace_budget(model,4096,torch.float32,{4}),
                             attention_page_workspace_budget(model,1_000_000,torch.float32,{4}))
            for query_tokens in (1,128):
                self.assertEqual(attention_page_workspace_budget(model,1_000_000,torch.float32,{8},query_tokens),
                                 attention_page_workspace_budget(model,4096,torch.float32,{8},query_tokens))
            self.assertGreater(attention_page_workspace_budget(model,4096,torch.float32,{4,8}),0)
            self.assertLess(initial,session.allocated_bytes)
            session.run([1,2,3,4,5,6,7])
            resident=session.bytes()
            self.assertEqual(resident-initial,2*256*4*4)
            session.run([8])
            self.assertEqual(session.bytes(),resident)
            session.check_storage()
            self.assertTrue(all(not hasattr(c,"pool") for state in session.states.values() for _,c in state.compressors()))
        finally:
            session.close()
        self.assertEqual(session.bytes(),0)

    @torch.inference_mode()
    def test_static_session_below_first_compression_boundary(self):
        # A short real request no longer needs a fake max-context allocation
        # or even one completed summary for the static decode graph.
        torch.manual_seed(3)
        b=torch.nn.Module()
        setattr(b,"i",4); b.mixer=mixer(2,"fused")
        for name,value in (("norm_weight",torch.ones(8)),("norm2_weight",torch.ones(8)),
                           ("mlp_fc1_weight",torch.randn(16,8)*.1),("mlp_fc2_weight",torch.randn(8,8)*.1)):
            b.register_buffer(name,value)
        model=SimpleNamespace(blocks=[b],embedding=torch.randn(32,8)*.1,
                              head=torch.randn(32,8)*.1,final_norm=torch.ones(8))
        session=IQSession(model,3,torch.device("cpu"),torch.float32,None,None,{4},static_decode=True)
        ref=IQSession(model,3,torch.device("cpu"),torch.float32,None,None,{4})
        try:
            torch.testing.assert_close(session.run([1,2]),ref.run([1,2]),atol=0,rtol=0)
            torch.testing.assert_close(session.run([3]),ref.run([3]),atol=2e-6,rtol=2e-5)
            session.check_storage()
            self.assertTrue(all(c.bank.bytes()==0 for _,c in session.states[4].compressors()))
        finally:
            session.close(); ref.close()

    @torch.inference_mode()
    def test_production_width_banks_and_rates(self):
        # Real compressed-attention widths/rates, sparse selection and local
        # ring. Reduced hidden projection width keeps this a CPU operator
        # regression rather than claiming checkpoint inference.
        torch.manual_seed(32)
        cfg=dataclasses.replace(mixer().core.config,hidden_size=64,num_attention_heads=64,
            head_dim=128,index_n_heads=64,index_head_dim=128,partial_rotary_dim=64,
            q_lora_rank=64,o_groups=8,o_lora_rank=32,sliding_window=128,
            hca_compress_rate=128,index_topk=32,max_position_embeddings=2048)
        m=AttentionMixer(cfg,"fused").eval()
        x=torch.randn(1,1030,64)*.1
        with torch.autocast("cpu",dtype=torch.bfloat16):
            paged=AttentionCache(m,1280,torch.device("cpu"),torch.bfloat16,page_rows=256)
            dense=AttentionCache(m,1280,torch.device("cpu"),torch.bfloat16,page_rows=512)
            torch.testing.assert_close(paged.prefill(m,x[:,:1023]),dense.prefill(m,x[:,:1023]),atol=0,rtol=0)
            for t in range(1023,1030):
                expected,_=original_attention_forward(m,x[:,:t+1],torch.tensor([t]),torch.zeros(1,dtype=torch.long),torch.zeros(1))
                actual=paged.decode(m,x[:,t:t+1])
                torch.testing.assert_close(actual,dense.decode(m,x[:,t:t+1]),atol=0,rtol=0)
                torch.testing.assert_close(actual,expected[:,-1:],atol=.005,rtol=.02)
            for name,comp in paged.compressors():
                torch.testing.assert_close(comp.values(),getattr(dense,name).values(),atol=0,rtol=0)
            paged.check_storage()
            self.assertEqual(paged.bytes(),paged.expected_bytes(1030))
            assert paged.csa is not None
            self.assertEqual(len(paged.csa.bank.pages),2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
