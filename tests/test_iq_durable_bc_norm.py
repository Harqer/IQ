"""Native FP32 B/C RMSNorm: BF16/FP16 boundary and independent oracle."""
import unittest
from unittest.mock import patch

import torch
from iq_model.state.mamba3_cpu import _RMSNormCPU, _rms_norm_ref_cpu
from iq_runtime.qualification import verify_mamba_bc_norm


class BCNormTests(unittest.TestCase):
    @torch.inference_mode()
    def test_captured_midpoint_eager_and_compiled(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                result = verify_mamba_bc_norm(torch.device("cpu"), dtype, "aot_eager", False)
                self.assertTrue(result["parity"])
                self.assertTrue(result["compiled"])
                self.assertEqual(result["elements"], 3072)

    @torch.inference_mode()
    def test_negative_control_rejects_wrong_rounding(self):
        original = _RMSNormCPU.forward
        def wrong_rounding(module, x, z=None):
            result = original(module, x, z).clone()
            result[...,119] = -1.46875
            return result
        with patch.object(_RMSNormCPU, "forward", wrong_rounding):
            with self.assertRaises(AssertionError):
                verify_mamba_bc_norm(torch.device("cpu"), torch.bfloat16, None, False)

    def test_native_plain_norm_gradients_against_independent_fp64(self):
        g = torch.Generator().manual_seed(42)
        x = torch.randn(2,4,128,generator=g).requires_grad_()
        norm = _RMSNormCPU(128,eps=1e-5,dtype=torch.float32)
        norm.weight.data.copy_(torch.randn(128,generator=g))
        a = norm(x)
        dx, dw = torch.autograd.grad(a.square().sum(),(x,norm.weight))
        xx, ww = x.detach().double().requires_grad_(),norm.weight.detach().double().requires_grad_()
        expected = xx * ww / (xx.square().mean(-1,keepdim=True)+1e-5).sqrt()
        ex, ew = torch.autograd.grad(expected.square().sum(),(xx,ww))
        torch.testing.assert_close(a.double(),expected,atol=1e-6,rtol=2e-6)
        torch.testing.assert_close(dx.double(),ex,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(dw.double(),ew,atol=5e-6,rtol=3e-6)

    @torch.inference_mode()
    def test_grouped_gated_path_retains_source_formula(self):
        x=torch.randn(2,128,dtype=torch.bfloat16)
        z=torch.randn_like(x)
        norm=_RMSNormCPU(128,group_size=64,dtype=x.dtype)
        ref=_rms_norm_ref_cpu(x,norm.weight,None,z=z,eps=norm.eps,group_size=64)
        torch.testing.assert_close(norm(x,z),ref,atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
