"""Regression for the compiled SSD input storage contract and recurrent gradients."""

import unittest

import torch
from iq_model.state.mamba3_cpu import CPUConfig, Mamba3CPU
from iq_runtime.model import (
    parallel_chunk,
    parallel_prefill_features,
    project_mamba_features,
)


class SSDBoundaryTests(unittest.TestCase):
    def test_owned_tiles_and_recurrent_state_propagate_gradients(self):
        config = CPUConfig(
            d_model=32, num_layers=24, d_state=16, headdim=8,
            mimo_rank=4, chunk_size=8,
        )
        names = (
            "q", "k", "v", "old_k", "old_v", "initial",
            "log_a", "beta", "gamma", "mimo_x", "initial_low",
        )
        for dtype in (torch.float32, torch.bfloat16):
            for batch in (1, 4):
                # One full tile per invocation (training) and a longer
                # invocation containing full and partial tiles (prefill).
                for pieces in ((8, 8, 1), (17,)):
                    with self.subTest(dtype=dtype, batch=batch, pieces=pieces):
                        generator = torch.Generator().manual_seed(197)
                        mixer = Mamba3CPU(
                            config, layer_idx=21, dtype=dtype, device="cpu"
                        ).requires_grad_(False)
                        with torch.no_grad():
                            for weight in (
                                mixer.core.in_proj.weight,
                                mixer.core.out_proj.weight,
                            ):
                                weight.copy_(
                                    torch.randn(weight.shape, generator=generator)
                                    .mul(0.125).to(dtype)
                                )

                        x = (
                            torch.randn(
                                (batch, sum(pieces), config.d_model),
                                generator=generator,
                            ).mul(0.125).to(dtype).requires_grad_()
                        )
                        lengths: list[int] = []

                        def checked_chunk(*args, lengths=lengths):
                            for name, tensor in zip(names, args, strict=True):
                                self.assertTrue(tensor.is_contiguous(), name)
                                self.assertEqual(tensor.storage_offset(), 0, name)
                                self.assertEqual(
                                    tensor.untyped_storage().nbytes(),
                                    tensor.numel() * tensor.element_size(),
                                    name,
                                )
                            q, k, v, old_k, old_v, initial, *_ = args
                            self.assertTrue(q.requires_grad and k.requires_grad and v.requires_grad)
                            if lengths:
                                self.assertTrue(old_k.requires_grad)
                                self.assertTrue(old_v.requires_grad)
                                self.assertTrue(initial.requires_grad)
                            lengths.append(q.shape[1])
                            return parallel_chunk(*args)

                        state = None
                        outputs = []
                        for piece in x.split(pieces, dim=1):
                            features, state = parallel_prefill_features(
                                mixer, piece, state, chunk_size=8,
                                chunk_fn=checked_chunk,
                            )
                            for tensor in (state.angle, state.angle_low, state.ssm, state.ssm_low, state.k, state.v):
                                self.assertTrue(tensor.requires_grad)
                                self.assertTrue(tensor.is_contiguous())
                                self.assertEqual(tensor.storage_offset(), 0)
                                self.assertEqual(
                                    tensor.untyped_storage().nbytes(),
                                    tensor.numel() * tensor.element_size(),
                                )
                            outputs.append(
                                project_mamba_features(mixer, features, dtype)
                            )

                        self.assertEqual(lengths, [8, 8, 1])
                        if state is None:
                            raise AssertionError("Missing final recurrent state")
                        output = torch.cat(outputs, dim=1)
                        values = (
                            output, state.angle, state.ssm, state.k, state.v
                        )
                        self.assertTrue(all(bool(torch.isfinite(t).all()) for t in values))
                        loss = sum(t.float().square().mean() for t in values)
                        assert isinstance(loss, torch.Tensor)
                        grad, = torch.autograd.grad(loss, x)
                        self.assertTrue(bool(torch.isfinite(grad).all()))
                        self.assertTrue(bool(torch.count_nonzero(grad)))


if __name__ == "__main__":
    unittest.main()
