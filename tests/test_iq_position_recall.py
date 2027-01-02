"""Offline diagnostic controls. Random weights are never evidence of trained recall."""

import re
from unittest.mock import patch

import pytest
import torch

from diagnostics.numerical_parity import position_recall as probe
from diagnostics.numerical_parity.synthetic_24 import Model
from iq_model.state.mamba3_cpu import Mamba3CPU


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [
            int(x) % 100 if x.isdigit() else ord(x) % 128
            for x in re.findall(r"\d+|.", text, re.DOTALL)
        ]


def test_equal_inputs_and_correct_answer():
    rows = list(probe.cases(Tokenizer(), 512, 2))
    assert len(rows) == 6
    for group in (rows[:3], rows[3:]):
        assert len({tuple(sorted(r[3])) for r in group}) == 1
        assert len({tuple(r[3]) for r in group}) == 3
        assert len({r[-1] for r in group}) == 1
        for _, _, offset, ids, answer in group:
            assert len(ids) == 512
            assert (
                ids[offset + len("\nThe access code for key ") + len("X is ")] == answer
            )


def test_paired_scoring_uses_the_same_prompts():
    rows = list(probe.cases(Tokenizer(), 512, 1))
    answer = rows[0][-1]
    with (
        patch.object(probe, "restore_foundation") as restore,
        patch.object(
            probe,
            "predict",
            side_effect=[answer, answer, answer, answer, answer + 1, answer],
        ) as pred,
    ):
        model = torch.nn.Module()
        model.register_buffer("embedding", torch.zeros(1))
        result = probe.compare(model, Tokenizer(), {}, 512, 1)
    restore.assert_called_once()
    assert result["middle_delta_correct"] == 1
    assert [c.args[-1] for c in pred.call_args_list] == [r[3] for r in rows] * 2


def test_real_cpu_sessions_and_strict_baseline():
    model = Model(11, 0.65)
    for i in probe.LAYERS:
        model.blocks[i - 1].mixer.float()
    weights = {
        f"backbone.layers.{i - 1}.mixer.{k}": v.clone()
        for i in probe.LAYERS
        for k, v in model.blocks[0].mixer.core.state_dict().items()
    }
    ids = list(range(17))
    assert 0 <= probe.predict(model, probe.LAYERS, ids) < 128
    with pytest.raises(RuntimeError):
        probe.restore_foundation(model, {}, probe.LAYERS)
    probe.restore_foundation(model, weights, probe.LAYERS)
    assert sum(isinstance(b.mixer, Mamba3CPU) for b in model.blocks) == 24
    assert 0 <= probe.predict(model, (), ids) < 128


def test_auto_device_keeps_cpu_and_prefers_native_tpu():
    with (
        patch.object(probe, "hardware_signals", return_value=(False, False)),
        patch.object(probe, "initialize") as init,
    ):
        assert probe.recall_device() == torch.device("cpu")
        init.assert_not_called()
    with (
        patch.object(probe, "hardware_signals", return_value=(True, False)),
        patch.object(probe, "initialize") as init,
        patch.object(probe, "precision_probe") as check,
    ):
        device = init.return_value.device
        assert probe.recall_device() is device
        init.assert_called_once_with("tpu")
        check.assert_called_once_with(
            device, backend=None, compute_dtype=torch.bfloat16
        )
