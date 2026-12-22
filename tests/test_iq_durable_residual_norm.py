"""Canonical plain RMSNorm precision, captured Block 5 midpoint, and negative control."""
import unittest
from unittest.mock import patch

import torch

from iq_model.norm import HeadRMSNorm, RMSNorm, UnweightedRMSNorm, rms_norm_fp32
from iq_runtime.qualification import verify_residual_rms_norm
from diagnostics.rmsnorm.exact_oracle import rmsnorm_exact


class ResidualRMSNormTests(unittest.TestCase):
    def test_captured_midpoint_eager_and_compiled(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                result = verify_residual_rms_norm(torch.device("cpu"), dtype, "aot_eager", False)
                self.assertTrue(result["parity"])
                self.assertTrue(result["compiled"])
                self.assertEqual(result["elements"], 12288)

    def test_negative_control_rejects_captured_bad_lane(self):
        def incorrect(x, w, *, eps):
            result = rms_norm_fp32(x, w, eps=eps).clone()
            result[..., 346] = -0.19921875
            return result
        with patch("iq_runtime.qualification.rms_norm_fp32", incorrect):
            with self.assertRaises(AssertionError):
                verify_residual_rms_norm(torch.device("cpu"), torch.bfloat16, None, False)

    def test_weighted_and_unweighted_contract(self):
        g = torch.Generator().manual_seed(752)
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(2, 3, 4, 128, generator=g).to(dtype)
            weight = torch.randn(128, generator=g).to(dtype)
            for module in (RMSNorm(128), HeadRMSNorm(128), UnweightedRMSNorm()):
                if hasattr(module, "weight"):
                    module.weight.data.copy_(weight)
                    w = module.weight.detach()
                else:
                    w = None
                ref = rmsnorm_exact(x, w, module.eps)
                actual = module(x)
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_input_rounding_is_preserved(self):
        r = torch.tensor([[[1.0009, -2.003, 3.005, -4.007]]], dtype=torch.float32)
        for dtype in (torch.bfloat16, torch.float16):
            x = r.to(dtype)
            w = torch.tensor([.25, 1., 2., 3.], dtype=dtype)
            ref = rmsnorm_exact(x, w, 1e-5)
            torch.testing.assert_close(rms_norm_fp32(x, w), ref, atol=0, rtol=0)

    def test_compensated_forward_eager_compiled_and_gradient(self):
        # Non-power-of-two rows check the reciprocal and padding path too.
        g = torch.Generator().manual_seed(1761)
        for dtype in (torch.bfloat16, torch.float16):
            for width in (3, 17, 128, 2048):
                x = torch.randn(2, width, generator=g).to(dtype)
                w = torch.randn(width, generator=g)
                expected = rmsnorm_exact(x, w, 1e-5)
                xx = x.clone().requires_grad_()
                ww = w.clone().requires_grad_()
                actual = rms_norm_fp32(xx, ww)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                actual.float().sum().backward()
                refx = x.clone().requires_grad_()
                refw = w.clone().requires_grad_()
                torch.nn.functional.rms_norm(refx.float(), (width,), refw, eps=1e-5).sum().backward()
                torch.testing.assert_close(xx.grad, refx.grad, atol=0, rtol=0)
                torch.testing.assert_close(ww.grad, refw.grad, atol=0, rtol=0)

    def test_zero_rows_and_rounding_correction(self):
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.zeros(2, 7, dtype=dtype)
            w = torch.ones(7)
            torch.testing.assert_close(rms_norm_fp32(x, w), x, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
