"""Exercise bulk readiness orchestration without pretending to evaluate model weights."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from iq_runtime.readiness import CASES, case_record, generate_case, matches, run_bulk


class Session:
    def __init__(self):
        self.pos = 0
        self.closed = False
        self.allocated_bytes = 64

    def bytes(self):
        return 64

    def check_storage(self):
        assert self.bytes() == self.allocated_bytes

    def run(self, piece, check_finite=False):
        self.pos += len(piece)
        return 1 if self.pos == 2 else 2

    def close(self):
        self.closed = True


class Timer:
    def run(self, fn):
        return fn(), 2., 2.


class ReadinessTests(unittest.TestCase):
    def test_first_answer_only(self):
        self.assertTrue(matches(CASES[0], "  Paris, France."))
        self.assertFalse(matches(CASES[0], "London. Paris is another city."))
        self.assertFalse(matches(CASES[0], "Not Paris"))
        self.assertTrue(matches(CASES[1], "12."))
        self.assertFalse(matches(CASES[1], "120"))
        self.assertFalse(case_record(CASES[0], "Paris", [])["answer_passed"])

    def namespace(self):
        session = Session()
        checks = []
        def check(label, a, b, top):
            checks.append((label, a, b, top))
            if a != b or not top:
                raise AssertionError("bad parity")
        ns = {
            "MAX_CONTEXT": 8,
            "model": SimpleNamespace(vocab_size=128),
            "tokenizer": SimpleNamespace(
                encode=lambda *_a, **_k: [7, 8],
                decode=lambda *_a, **_k: " Paris",
            ),
            "make_session": lambda capacity: session,
            "stop_token_ids": lambda _: {2},
            "Timer": Timer,
            "select_token": lambda logits: (logits, 0.),
            "reference_logits": lambda prefix: 1 if len(prefix) == 2 else 2,
            "check_close": check,
            "acc": SimpleNamespace(reset_peak=lambda: None, info=lambda: (1000, 2000), peak=lambda: 700),
            "MEMORY_RESERVE_BYTES": 200,
        }
        return ns, session, checks

    def test_actual_cached_ids_and_reference_checks(self):
        ns, session, checks = self.namespace()
        result = generate_case(ns, CASES[0], 4)
        self.assertEqual(result["generated_ids"], [1, 2])
        self.assertEqual(len(checks), 2)
        self.assertTrue(all(c[-1] for c in checks))
        self.assertTrue(result["answer_passed"])
        self.assertTrue(result["numerical_parity"])
        self.assertTrue(result["memory_reserve_passed"])
        self.assertTrue(session.closed)

    def test_bad_reference_fails_and_closes_session(self):
        ns, session, _ = self.namespace()
        ns["reference_logits"] = lambda _: 9
        with self.assertRaisesRegex(AssertionError, "bad parity"):
            generate_case(ns, CASES[0], 4)
        self.assertTrue(session.closed)

    def test_bulk_reuses_real_baseline_and_preserves_quality_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            baseline = {
                "prompt": CASES[0].prompt,
                "checkpoint_sha256": "hash", "parity": "passed",
                "generated_ids": [1], "continuation": " Paris",
                "prefill_and_first_token_wall_ms": 4.,
                "decode_step_wall_tokens_per_second": None,
                "cache_bytes": 64, "peak_allocated_bytes": 500,
            }
            (work / "result.json").write_text(json.dumps(baseline))
            (work / "benchmark.json").write_text(json.dumps({
                "numerical_gate_passed": True, "generation_passed": True,
                "memory_reserve_passed": True, "candidate_speedup_passed": True,
            }))
            ns: dict[str, Any] = {
                "WORK": work, "RUN_ID": "run", "REV": "rev",
                "PARITY_RECORD": {"trained_context": {"passed": True, "context": 4096}},
                "MAX_CONTEXT": 4096, "MAX_NEW_TOKENS": 8,
                "CONTEXT_LIMITS": {"qualification_window": 4096},
                "manifest": {"training_sha256": "hash"},
                "atomic_json": lambda path, report: path.write_text(json.dumps(report)),
                "event": lambda *_a, **_k: None,
            }
            def other(_ns, case, _max):
                return case_record(case, "incorrect", [9],
                                   numerical_parity=True, memory_reserve_passed=True)
            with patch("iq_runtime.readiness.generate_case", side_effect=other) as generate:
                report = run_bulk(ns)
            self.assertEqual(generate.call_count, len(CASES)-1)
            self.assertEqual(report["quality_correct"], 1)
            self.assertFalse(report["workload_passed"])
            self.assertTrue(report["numerical_parity_passed"])
            self.assertFalse(report["production_certified"])
            self.assertEqual(json.loads((work/"readiness.json").read_text()), report)

            ns["PARITY_RECORD"]["trained_context"]["passed"] = False
            with self.assertRaisesRegex(RuntimeError, "requires the current"):
                run_bulk(ns)


if __name__ == "__main__":
    unittest.main()
