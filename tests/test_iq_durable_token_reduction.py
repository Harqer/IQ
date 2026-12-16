"""Greedy reduction correctness; hardware probe is performed on the real T4."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import torch

from iq_runtime.cache import select_token, native_token_statistics
from iq_runtime.cuda_reduction import verify_token_reduction


class TokenReductionTests(unittest.TestCase):
    def test_native_stats_match_original_log_softmax(self):
        torch.manual_seed(19)
        for size in (1,31,32,33,255,256,257,40961,128256):
            for shift in (0.,10000.):
                logits=torch.randn(size)+shift
                logits[0]=logits[-1]=shift+20.
                chosen,lp=select_token(logits)
                self.assertEqual(chosen,0)
                oracle=-(logits.double()-logits[chosen].double()).logsumexp(0)
                # FP64 oracle is the primary gate. The original float32
                # log_softmax itself can drift by several micro-units at 128k.
                torch.testing.assert_close(torch.tensor(lp,dtype=torch.float64),oracle,rtol=2e-6,atol=2e-6)
                torch.testing.assert_close(torch.tensor(lp),logits.log_softmax(-1)[chosen],rtol=2e-5,atol=2e-5)
        self.assertEqual(select_token(torch.full((100,),-3.4028234663852886e38))[0],0)
        for value in (math.nan,math.inf,-math.inf):
            with self.assertRaises(FloatingPointError): select_token(torch.tensor([1.,value,2.]))

    def test_probe_negative_controls(self):
        # Exercise the probe against the native CPU oracle as a stand-in only;
        # a failing token index, finite flag or probability must be rejected.
        with patch('iq_runtime.cuda_reduction.reduce_token',side_effect=native_token_statistics):
            verify_token_reduction(torch.device('cpu'))
        for col in (0,1,2):
            def bad(logits):
                stats=native_token_statistics(logits)
                stats[col]+=1.
                return stats
            with patch('iq_runtime.cuda_reduction.reduce_token',side_effect=bad),self.assertRaises(AssertionError):
                verify_token_reduction(torch.device('cpu'))

    @unittest.skipUnless(shutil.which('g++'),'host C++ compiler unavailable')
    def test_portable_cuda_merge_header_actual_cpp(self):
        # Exercise the same math used by the CUDA device code on the host.
        # This is NOT CUDA compilation or warp execution.
        include=Path(__file__).resolve().parents[1]/'iq_runtime'/'cuda'
        code=r'''
#include "token_reduce.h"
#include <cassert>
#include <vector>
#include <limits>
int main() {
  for (int count : {1,31,32,33,255,256,257,40961,128256}) {
    std::vector<float> x(count);
    std::vector<IQPartial> blocks(160,iq_identity());
    double expected=0.;
    for(int i=0;i<count;++i) {
      x[i]=(i==0 || i==count-1)?19.f:float(i%29-14);
      expected+=std::exp(double(x[i])-19.);
    }
    for(int b=0;b<160;++b) {
      // Mirror grid-stride, per-thread, then block aggregation order.
      std::vector<IQPartial> lanes(256,iq_identity());
      for(int t=0;t<256;++t)
        for(int i=b*256+t;i<count;i+=160*256)
          lanes[t]=iq_merge(lanes[t],iq_element(x[i],i));
      for(int s=128;s>0;s/=2)
        for(int t=0;t<s;++t) lanes[t]=iq_merge(lanes[t],lanes[t+s]);
      blocks[b]=lanes[0];
    }
    IQPartial final=iq_identity();
    for(auto v:blocks) final=iq_merge(final,v);
    assert(final.index==0 && final.finite && final.maximum==19.f);
    assert(std::abs(std::log(double(final.sum))-std::log(expected))<2.e-6);
  }
  auto low=iq_merge(iq_identity(),iq_element(-FLT_MAX,17));
  assert(low.finite && low.index==17 && low.sum==1.f);
  for (float bad: {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})
    assert(!iq_merge(iq_element(1.f,0),iq_element(bad,1)).finite);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'probe.cpp'; exe=Path(tmp)/'probe'; src.write_text(code)
            subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(include),str(src),'-o',str(exe)],check=True,capture_output=True)
            subprocess.run([str(exe)],check=True,capture_output=True)
