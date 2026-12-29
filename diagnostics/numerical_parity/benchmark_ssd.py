"""CPU-only full-geometry SSD timing; not an accelerator throughput claim."""
import argparse
import statistics
import time

import torch

from iq_runtime.model import parallel_chunk


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('eager','inductor'),default='inductor')
    parser.add_argument('--repetitions',type=int,default=7)
    args=parser.parse_args()
    if args.repetitions<1:
        parser.error('repetitions must be positive')
    torch.manual_seed(17)
    torch.set_num_threads(1)
    b,t,r,n,s,p=1,8,4,64,128,64
    def bf(*shape):
        return torch.randn(shape).bfloat16()
    operands=(bf(b,t,r,n,s),bf(b,t,r,n,s),bf(b,t,n,p),bf(b,r,n,s),bf(b,n,p),
              torch.randn(b,n,p,s),-torch.rand(b,t,n),torch.rand(b,t,n),
              torch.rand(b,t,n),torch.randn(n,r,p))
    fn=parallel_chunk if args.backend=='eager' else torch.compile(
        parallel_chunk,backend='inductor',fullgraph=True,dynamic=False)
    with torch.inference_mode():
        expected=parallel_chunk(*operands)
        actual=fn(*operands)
        for a,e in zip(actual,expected):
            torch.testing.assert_close(a,e,atol=1e-5,rtol=2e-5)
        for _ in range(2):
            fn(*operands)
        timings=[]
        for _ in range(args.repetitions):
            start=time.perf_counter()
            fn(*operands)
            timings.append(1000*(time.perf_counter()-start))
    print(f'{torch.__version__} {args.backend} median_ms={statistics.median(timings):.3f}')


if __name__=='__main__':
    main()
