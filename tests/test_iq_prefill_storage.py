"""Regression for compiled Mamba prefill input ownership without changing recurrence."""
import unittest
from types import SimpleNamespace

import torch

from iq_model.state.mamba3_cpu import CPUConfig, CPUMamba3State, Mamba3CPU
from iq_runtime.cache import (
    dense_mamba_prefill_features,
    dense_mamba_prefill_projection,
    prefill_mamba_block,
    residual_mlp,
)
from iq_runtime.model import parallel_prefill_features
from iq_runtime.qualification import verify_mamba_prefill_graph


class PrefillStorageTests(unittest.TestCase):
    @torch.inference_mode()
    def test_owned_tiles_preserve_values_and_recurrent_state(self):
        tile = 8
        length = 9 * tile + 6
        config = CPUConfig(32, 1, d_state=16, headdim=16)
        generator = torch.Generator().manual_seed(71)
        dtype = torch.bfloat16

        def weight(*shape: int) -> torch.Tensor:
            return (torch.randn(shape, generator=generator) * .1).to(dtype)

        mixer = Mamba3CPU(config, layer_idx=0, dtype=dtype, device="cpu")
        mixer.core.in_proj.weight.copy_(weight(*mixer.core.in_proj.weight.shape))
        mixer.core.out_proj.weight.copy_(weight(*mixer.core.out_proj.weight.shape))
        block = SimpleNamespace(
            mixer=mixer,
            norm_weight=torch.ones(32, dtype=dtype),
            norm2_weight=torch.ones(32, dtype=dtype),
            mlp_fc1_weight=weight(64, 32),
            mlp_fc2_weight=weight(32, 32),
        )
        residual = weight(1, length, 32).float()
        pieces = residual.split(tile, dim=1)
        self.assertEqual(len(pieces), 10)
        self.assertGreater(len({p.storage_offset() for p in pieces}), 8)

        def fresh() -> CPUMamba3State:
            return CPUMamba3State.create(1, config, device="cpu", kv_dtype=dtype)

        expected_state = fresh()
        expected = prefill_mamba_block(
            block, residual, expected_state, parallel_prefill_features,
            dense_mamba_prefill_features, dense_mamba_prefill_projection,
            residual_mlp, tile, tile, dtype,
        )

        feature_calls: list[torch.Tensor] = []
        projection_calls: list[torch.Tensor] = []

        def check_layout(piece: torch.Tensor, index: int) -> None:
            self.assertEqual(piece.storage_offset(), 0)
            self.assertTrue(piece.is_contiguous())
            self.assertEqual(
                piece.untyped_storage().nbytes(),
                piece.numel() * piece.element_size(),
            )
            torch.testing.assert_close(piece, pieces[index], rtol=0, atol=0)

        def checked_tile(b, piece, state, prefill, chunk, dt):
            check_layout(piece, len(feature_calls))
            feature_calls.append(piece)
            return dense_mamba_prefill_features(b, piece, state, prefill, chunk, dt)

        def checked_projection(b, piece, features, dt):
            check_layout(piece, len(projection_calls))
            self.assertIs(piece, feature_calls[len(projection_calls)])
            projection_calls.append(piece)
            return dense_mamba_prefill_projection(b, piece, features, dt)

        actual_state = fresh()
        actual = prefill_mamba_block(
            block, residual, actual_state, parallel_prefill_features,
            checked_tile, checked_projection, residual_mlp, tile, tile, dtype,
        )
        self.assertEqual(len(feature_calls), 10)
        self.assertEqual(len(projection_calls), 10)
        self.assertEqual(feature_calls[-1].shape[1], 6)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name in ("angle", "angle_low", "ssm", "ssm_low", "k", "v"):
            torch.testing.assert_close(
                getattr(actual_state, name), getattr(expected_state, name),
                rtol=0, atol=0,
            )

    def test_real_compiled_prefill_beyond_default_cache_limit(self):
        policy = {
            "prefill_tile_tokens": 8,
            "ssd_chunk_tokens": 8,
            "mamba_prefill_compile_backend": "aot_eager",
            "mamba_compile_backend": "aot_eager",
            "deferred_fusion": False,
        }
        # Real MIMO, compiled entry points, the full-length MLP and decode;
        # not just a metadata-only or mocked graph test.
        torch.compiler.reset()
        try:
            result = verify_mamba_prefill_graph(
                torch.device("cpu"), torch.bfloat16, policy, .05, .01,
            )
        finally:
            torch.compiler.reset()
        self.assertTrue(result["parity"])
        self.assertEqual(result["prompt_tokens"], 78)
        self.assertEqual(result["decode_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
