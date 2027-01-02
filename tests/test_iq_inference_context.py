"""Context admission follows request and checkpoint geometry, not curriculum cap."""
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest

from iq_runtime.config import Settings, resolve_inference_context, trained_context


class ContextWindowTests(unittest.TestCase):
    def resolve(self, **overrides):
        args = dict(trained_tokens=512, positional_limit=1048576,
                    prompt_tokens=20, new_tokens=8, minimum_window=130)
        args.update(overrides)
        return resolve_inference_context(**args)

    def test_default_preserves_baseline_and_grows_for_long_prompt(self):
        self.assertEqual(trained_context(16), 512)
        self.assertEqual(self.resolve(), 512)
        self.assertEqual(self.resolve(prompt_tokens=4090, new_tokens=6), 4096)
        self.assertEqual(self.resolve(prompt_tokens=1048568), 1048576)

    def test_explicit_qualification_window_not_capped_by_training(self):
        for window in (1024, 4096, 32768, 1048576):
            with self.subTest(window=window):
                self.assertEqual(self.resolve(requested_window=window), window)

    def test_positional_resource_and_request_bounds(self):
        self.assertEqual(self.resolve(positional_limit=256), 256)
        for kw in (dict(positional_limit=4096, requested_window=4097),
                   dict(prompt_tokens=512, requested_window=512),
                   dict(requested_window=128), dict(prompt_tokens=0),
                   dict(requested_window=True), dict(new_tokens=0)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.resolve(**kw)

    def test_no_silent_shrinking_and_positive_config(self):
        self.assertEqual(Settings(inference_context_window=4096).inference_context_window, 4096)
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Settings(inference_context_window=value)
        with self.assertRaisesRegex(ValueError, "positional/resource"):
            self.resolve(positional_limit=32768, requested_window=1048576)

    def test_actual_validation_stage_admits_and_labels_extrapolation(self):
        path = Path(__file__).resolve().parents[1] / "experiments/mamba3-csa-hca/runtime/stages/08_validation.py"
        tree = ast.parse(path.read_text())
        admission = next(node for node in ast.walk(tree)
                         if isinstance(node, ast.With) and
                         any(isinstance(item.context_expr, ast.Call)
                             and isinstance(item.context_expr.func, ast.Name)
                             and item.context_expr.func.id == "stage"
                             and item.context_expr.args
                             and isinstance(item.context_expr.args[0], ast.Constant)
                             and item.context_expr.args[0].value == "inference_input_validation"
                             for item in node.items))
        code = compile(ast.Module(body=[admission], type_ignores=[]), str(path), "exec")
        configs = [SimpleNamespace(max_position_embeddings=4096, sliding_window=128,
                                   hca_compress_rate=128, csa_compress_rate=4),
                   SimpleNamespace(max_position_embeddings=8192, sliding_window=128,
                                   hca_compress_rate=128, csa_compress_rate=4)]
        blocks = [SimpleNamespace(i=i, mixer=SimpleNamespace(core=SimpleNamespace(config=c)))
                  for i, c in enumerate(configs, 1)]
        model = SimpleNamespace(blocks=blocks, training=False, vocab_size=128256)
        events = []
        ns = dict(trained_context=trained_context, manifest={"step": 16},
                  model=model, LAYERS=(1, 2), tokenizer=SimpleNamespace(encode=lambda *a, **k: [5]*20),
                  PROMPT="Example", MAX_NEW_TOKENS=8, SETTINGS=Settings(inference_context_window=4096),
                  FULL_CONTEXT_TEST=True, TARGET="tpu", stage=lambda _: nullcontext(),
                  event=lambda name, **kw: events.append((name, kw)))
        exec(code, ns)
        self.assertEqual(ns["MAX_CONTEXT"], 4096)
        evidence = next(payload for name, payload in events if name == "inference.context")
        self.assertEqual(evidence["trained_tokens"], 512)
        self.assertEqual(evidence["positional_limit"], 4096)
        self.assertTrue(evidence["extrapolation"])
        ns["FULL_CONTEXT_TEST"] = False
        with self.assertRaisesRegex(RuntimeError, "full requested-context"):
            exec(code, ns)
        ns["SETTINGS"] = Settings(inference_context_window=4097)
        ns["FULL_CONTEXT_TEST"] = True
        with self.assertRaisesRegex(ValueError, "positional/resource"):
            exec(code, ns)


if __name__ == "__main__":
    unittest.main()
