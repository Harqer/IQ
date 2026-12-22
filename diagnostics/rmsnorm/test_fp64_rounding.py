"""Exercise the actual tensor conversion with exact midpoint neighbors."""
import torch
from exact_oracle import midpoint
from fp64_rounding import round_fp64, cast_fp64


def main():
    for dtype, p, bias in ((torch.bfloat16, 7, 127), (torch.float16, 10, 15)):
        inf = (2*bias + 1) << p
        words = torch.arange(inf, dtype=torch.int32)
        mid = torch.tensor([float(midpoint(i, p, bias, inf-1)) for i in range(inf)],
                           dtype=torch.float64)
        lo = torch.nextafter(mid, torch.full_like(mid, -torch.inf))
        hi = torch.nextafter(mid, torch.full_like(mid, torch.inf))
        expected_mid = words + (words & 1)
        for x, answer in ((lo, words), (mid, expected_mid), (hi, words+1),
                          (-hi, (words+1)|32768), (-mid, expected_mid|32768),
                          (-lo, words|32768)):
            actual = round_fp64(x, dtype).view(torch.int16)
            assert torch.equal(actual, answer.to(torch.int16))
        special = torch.tensor([0., -0., float("inf"), -float("inf"),
                                float("nan")], dtype=torch.float64)
        actual = round_fp64(special, dtype)
        assert torch.equal(actual[:4].view(torch.int16), special[:4].to(dtype).view(torch.int16))
        assert bool(torch.isnan(actual[-1]))
        x = torch.tensor([0.25, -1., 2., -3.], dtype=torch.float64, requires_grad=True)
        y = cast_fp64(x, dtype)
        upstream = torch.tensor([1., -2., 3., 4.], dtype=dtype)
        grad, = torch.autograd.grad(y, x, upstream)
        assert torch.equal(grad, upstream.double())
        print("ACTUAL TENSOR RNE PASS", dtype, 6*inf, "midpoint neighbors and gradient", flush=True)


if __name__ == "__main__":
    main()
