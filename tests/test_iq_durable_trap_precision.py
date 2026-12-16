"""FP64 coefficient oracle and a nonzero-boundary recurrent-state test."""
import unittest
import torch
from torch.nn import functional as F
from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU
from iq_runtime.model import parallel_chunk, parallel_prefill


class TrapPrecisionTests(unittest.TestCase):
    @staticmethod
    @torch.no_grad()
    def fixture():
        cfg = CPUConfig(16, 1, d_state=8, headdim=8)
        mixer = Mamba3CPU(cfg, dtype=torch.bfloat16, device='cpu')
        c = mixer.core
        raw = torch.tensor([8., -8., 20., -20.], dtype=torch.bfloat16)
        offset = 2*c.d_inner + 2*cfg.d_state*cfg.mimo_rank + 2*cfg.nheads
        c.in_proj.weight[offset:offset+cfg.nheads, 0] = raw
        x = torch.zeros(1, 1, cfg.d_model, dtype=torch.bfloat16)
        x[..., 0] = 1

        def initial():
            st = CPUMamba3State.create(batch=1, config=cfg, device=x.device, kv_dtype=x.dtype)
            st.k.fill_(1)
            st.v.fill_(1)
            return st

        return mixer, raw, offset, x, initial

    @torch.inference_mode()
    def test_bf16_projection_retains_both_trapezoid_terms(self):
        mixer, raw, _, x, initial = self.fixture()
        c = mixer.core
        # All current V projections and initial SSM are zero, so the final
        # state isolates the previous-token contribution exactly.
        dt = F.softplus(c.dt_bias.double())
        beta = torch.sigmoid(-raw.double()) * dt * (-dt).exp()
        gamma = torch.sigmoid(raw.double()) * dt
        captured = []

        def observe(*args):
            captured.append((args[7], args[8]))
            return parallel_chunk(*args)

        _, actual = parallel_prefill(mixer, x, initial(), chunk_fn=observe)
        _, step = mixer.step(x[:, 0], initial())
        for a, e in zip(captured[0], (beta, gamma)):
            torch.testing.assert_close(a.flatten().double(), e, atol=0, rtol=2e-6)
        expected = beta[None, :, None, None].expand_as(actual.ssm)
        torch.testing.assert_close(actual.ssm.double(), expected, atol=0, rtol=2e-6)
        torch.testing.assert_close(step.ssm.double(), expected, atol=0, rtol=2e-6)

        legacy = (1-raw.sigmoid().double()) * dt * (-dt).exp()
        self.assertEqual(legacy[0].item(), 0)
        self.assertGreater(beta[0].item(), 0)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(legacy, beta, atol=0, rtol=2e-6)


    def test_small_coefficient_gradients_match_fp64(self):
        # Exercise the vulnerable smaller term for each sign of the logit.
        # The larger sigmoid can still naturally round to 1 in FP32.
        for recurrent in (False, True):
            for previous in (False, True):
                mixer, raw, offset, x, initial = self.fixture()
                cfg, c = mixer.config, mixer.core
                state = initial()
                if not previous:
                    with torch.no_grad():
                        c.in_proj.weight[c.d_inner:2*c.d_inner, 0] = 1
                        state.v.zero_()
                dt = F.softplus(c.dt_bias.detach().double())
                slope = torch.sigmoid(raw.double()) * torch.sigmoid(-raw.double())
                expected = (-slope * dt * (-dt).exp() if previous else slope * dt)
                expected *= cfg.headdim * cfg.d_state
                if recurrent:
                    _, state = mixer.step(x[:, 0], state)
                else:
                    _, state = parallel_prefill(mixer, x, state)
                grad, = torch.autograd.grad(state.ssm.sum(), c.in_proj.weight)
                selected = raw > 0 if previous else raw < 0
                actual = grad[offset:offset+cfg.nheads, 0][selected]
                torch.testing.assert_close(actual, expected[selected].to(actual.dtype), atol=0, rtol=0)
                self.assertTrue(bool((actual != 0).all()))



if __name__ == '__main__':
    unittest.main()
