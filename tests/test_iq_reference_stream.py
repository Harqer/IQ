"""Independent, CPU-only checks against the existing full-prefix model."""

import pytest
import torch

from iq_runtime.prompt import prompt_ids
from iq_runtime.reference_stream import ReferenceAttention
from tests.iq_durable_fixture import mixer


def test_raw_training_prompt():
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert text == " π\n"
            return [99, 4, 7] if add_special_tokens else [4, 7]

    assert prompt_ids(Tokenizer(), " π\n", 8) == [4, 7]
    with pytest.raises(ValueError):
        prompt_ids(Tokenizer(), " π\n", 7)


@pytest.mark.parametrize("mode", ["csa", "hca", "fused"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_reference_against_dense(mode, dtype):
    torch.manual_seed(49)
    m = mixer(5, mode)
    x = (torch.randn(1, 397, 8) * 0.2).to(dtype)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        expected = m(x, None, None, None)[0]
        stream = ReferenceAttention()
        out = torch.cat(
            [
                stream.forward(m, part, i * 128)
                for i, part in enumerate(x.split(128, 1))
            ],
            1,
        )
        tol = (0.005, 0.02) if dtype == torch.bfloat16 else (2e-6, 2e-5)
        torch.testing.assert_close(out, expected, atol=tol[0], rtol=tol[1])


@torch.inference_mode()
def test_full_model_replay():
    from diagnostics.numerical_parity.synthetic_24 import DTYPE, LAYERS, Model
    from iq_runtime.reference_stream import replay

    model = Model(11, 0.65)
    ids = torch.randint(
        0, 128, (259,), generator=torch.Generator().manual_seed(65)
    ).tolist()
    expected = {}

    def capture(block, args, result):
        expected[block.i] = (args[0][:, -1:].clone(), result[0][:, -1:].clone())

    hooks = [block.register_forward_hook(capture) for block in model.blocks]
    with torch.autocast("cpu", dtype=DTYPE):
        hidden, _ = model(torch.tensor([ids]), None, None, None)
        dense = torch.nn.functional.linear(hidden[:, -1], model.head).float()[0]
        for hook in hooks:
            hook.remove()
        actual, inputs, outputs = replay(model, ids, DTYPE, LAYERS)
    assert len(expected) == len(inputs) == len(outputs) == 24
    for i, (before, after) in expected.items():
        torch.testing.assert_close(inputs[i], before, atol=0.05, rtol=0.01)
        torch.testing.assert_close(outputs[i], after, atol=0.05, rtol=0.01)
    torch.testing.assert_close(actual, dense, atol=0.05, rtol=0.01)
    assert actual.argmax() == dense.argmax()


@torch.inference_mode()
def test_requested_window_and_two_decodes():
    from diagnostics.numerical_parity.synthetic_24 import (
        DEVICE,
        DTYPE,
        CPUMamba3State,
        Model,
    )
    from iq_runtime.cache import IQSession
    from iq_runtime.model import parallel_prefill
    from iq_runtime.reference_stream import replay

    model = Model(11, 0.65)
    model.blocks = torch.nn.ModuleList([model.blocks[i] for i in (0, 3, 7)])
    ids = torch.randint(
        0, 128, (518,), generator=torch.Generator().manual_seed(65)
    ).tolist()
    session = IQSession(
        model,
        520,
        DEVICE,
        DTYPE,
        parallel_prefill,
        CPUMamba3State,
        [4, 8],
        static_decode=True,
        prefill_tile_tokens=8,
    )
    try:
        for i in range(3):
            actual = session.run(ids if not i else ids[-1:])
            with torch.autocast("cpu", dtype=DTYPE):
                expected, _, _ = replay(model, ids, DTYPE, [4, 8])
                hidden, _ = model(torch.tensor([ids]), None, None, None)
                dense = torch.nn.functional.linear(hidden[:, -1], model.head).float()[0]
            torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.01)
            for logits in (actual, expected):
                torch.testing.assert_close(logits, dense, atol=0.05, rtol=0.01)
                assert logits.argmax() == dense.argmax()
            ids.append(int(dense.argmax()))
        assert session.pos == 520
    finally:
        session.close()


@torch.inference_mode()
def test_more_than_256_hca_rows_and_stable_csa_ties():
    torch.manual_seed(114)
    m = mixer(3, "fused")
    m.core.index_weight_proj.weight.zero_()
    # 257 complete HCA groups plus a tail. A wrong global denominator
    # or last-page visibility rule must not silently pass.
    x = torch.randn(1, 2059, 8) * 0.23
    expected = m(x, None, None, None)[0]
    stream = ReferenceAttention()
    for i, part in enumerate(x.split(128, 1)):
        actual = stream.forward(m, part, i * 128)
    torch.testing.assert_close(actual, expected[:, 2048:], atol=2e-6, rtol=2e-5)


def test_real_tokenizer_special_token_policy():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tok = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[BOS]": 1, "π": 2, "hello": 3}, unk_token="[UNK]"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[BOS] $A", special_tokens=[("[BOS]", 1)]
    )
    from transformers import PreTrainedTokenizerFast

    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="[BOS]", unk_token="[UNK]"
    )
    assert wrapped.encode("hello π", add_special_tokens=True) == [1, 3, 2]
    assert prompt_ids(wrapped, "hello π", len(wrapped)) == [3, 2]
    with pytest.raises(ValueError):
        prompt_ids(wrapped, "", len(wrapped))


def test_admission_accounts_for_reference_history_not_dense_prefix():
    import ast
    from pathlib import Path

    from diagnostics.numerical_parity.synthetic_24 import DTYPE, LAYERS, Model
    from iq_runtime.cache import (
        HYBRID_PREFILL_TOKENS,
        attention_page_workspace_budget,
        cache_budget,
    )
    from iq_runtime.reference_stream import TILE

    path = (
        Path(__file__).resolve().parents[1]
        / "experiments/mamba3-csa-hca/runtime/stages/08_validation.py"
    )
    functions = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef)
        and n.name in ("memory_admission", "stream_workspace")
    ]
    ns = {
        "policy": {"prefill_tile_tokens": 8, "ssd_chunk_tokens": 8},
        "MEMORY_RESERVE_BYTES": 0,
        "attention_page_workspace_budget": attention_page_workspace_budget,
        "cache_budget": cache_budget,
        "TILE": TILE,
        "HYBRID_PREFILL_TOKENS": HYBRID_PREFILL_TOKENS,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102 - local stage functions only
    model = Model(11, 0.65)
    model.hidden_size = model.embedding.shape[-1]

    def estimate(n, stream):
        return ns["memory_admission"](model, n, DTYPE, LAYERS, stream_context=stream)

    a, b = (estimate(n, True) for n in (32768, 1_000_000))
    assert b["additional_bytes"] < estimate(1_000_000, False)["additional_bytes"]
    assert b["persistent_cache_bytes"] > a["persistent_cache_bytes"]
    assert b["additional_bytes"] - a["additional_bytes"] == 3 * (
        b["persistent_cache_bytes"] - a["persistent_cache_bytes"]
    )
