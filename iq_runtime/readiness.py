"""Bulk readiness smoke checks reusing an initialized, qualified IQ runtime."""

from dataclasses import dataclass
import json
import re
from typing import Any

from iq_runtime.prompt import prompt_ids


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    expected: str
    pattern: str


CASES = (
    Case("capital", "Question: What is the capital of France?\nAnswer:", "Paris",
         r"(?:the capital of france is\s+|it is\s+)?paris\b"),
    Case("arithmetic", "Question: What is 7 + 5?\nAnswer:", "12",
         r"(?:the answer is\s+)?(?:12|twelve)\b"),
    Case("knowledge", "Question: Which planet is the largest in the solar system?\nAnswer:", "Jupiter",
         r"(?:the largest planet is\s+|it is\s+)?jupiter\b"),
    Case("context_copy", "The warehouse access word is KITE42.\nQuestion: What is the access word?\nAnswer:", "KITE42",
         r"(?:the access word is\s+)?kite42\b"),
)


def matches(case: Case, continuation: str) -> bool:
    """A deliberately small first-answer smoke test, not a quality benchmark."""
    return re.match(case.pattern, continuation.lstrip(" \t\r\n\"'`:"), re.IGNORECASE) is not None


def case_record(case: Case, continuation: str, generated_ids: list[int], **metrics: Any) -> dict[str, Any]:
    return {
        "case": case.name,
        "prompt": case.prompt,
        "continuation": continuation,
        "generated_ids": generated_ids,
        "expected": case.expected,
        "answer_passed": bool(generated_ids) and matches(case, continuation),
        **metrics,
    }


def generate_case(ns: dict[str, Any], case: Case, max_new_tokens: int) -> dict[str, Any]:
    """One actual greedy cached trajectory with independent reference comparisons.

    A new cache per prompt prevents cross-request contamination. Model weights,
    graph functions, allocation geometry and numeric policy are reused.
    """
    tokenizer = ns["tokenizer"]
    ids = prompt_ids(tokenizer, case.prompt, ns["model"].vocab_size)
    if not ids or max_new_tokens <= 0 or len(ids) + max_new_tokens > ns["MAX_CONTEXT"]:
        raise ValueError("readiness request outside qualified context")
    session = ns["make_session"](len(ids) + max_new_tokens)
    generated: list[int] = []
    elapsed: list[float] = []
    stop = ns["stop_token_ids"](tokenizer)
    timer = ns["Timer"]()
    max_bytes = session.allocated_bytes
    try:
        ns["acc"].reset_peak()
        for i in range(max_new_tokens):
            prefix = ids + generated
            piece = ids if i == 0 else [generated[-1]]

            def forward():
                logits = session.run(piece, check_finite=False)
                chosen, _ = ns["select_token"](logits)
                return logits, int(chosen)

            (actual, chosen), ms, _ = timer.run(forward)
            expected = ns["reference_logits"](prefix)
            ns["check_close"](f"readiness_{case.name}_{i:03d}", actual, expected, top=True)
            session.check_storage()
            if session.pos != len(prefix) or session.bytes() > max_bytes:
                raise RuntimeError("readiness cache contract violated")
            generated.append(chosen)
            elapsed.append(float(ms))
            if chosen in stop:
                break
        free, total = ns["acc"].info()
        peak = ns["acc"].peak()
        reserve = ns["MEMORY_RESERVE_BYTES"]
        memory_passed = free >= reserve and peak <= total - reserve
        continuation = tokenizer.decode(generated, skip_special_tokens=True)
        return case_record(
            case, continuation, generated,
            numerical_parity=True,
            memory_reserve_passed=memory_passed,
            prefill_and_first_token_wall_ms=elapsed[0],
            decode_step_wall_tokens_per_second=(
                1000 * (len(elapsed) - 1) / sum(elapsed[1:])
                if len(elapsed) > 1 and sum(elapsed[1:]) > 0 else None
            ),
            cache_bytes=session.bytes(),
            peak_allocated_bytes=peak,
        )
    finally:
        session.close()


def run_bulk(ns: dict[str, Any]) -> dict[str, Any]:
    """Reuse one canonical full-context qualification and real first generation."""
    work = ns["WORK"]
    baseline = json.loads((work / "result.json").read_text())
    benchmark = json.loads((work / "benchmark.json").read_text())
    context = ns["PARITY_RECORD"]["trained_context"]
    if not (
        baseline.get("prompt") == CASES[0].prompt
        and baseline.get("checkpoint_sha256") == ns["manifest"]["training_sha256"]
        and baseline.get("parity") == "passed"
        and benchmark.get("generation_passed") is True
        and benchmark.get("numerical_gate_passed") is True
        and isinstance(context, dict)
        and context.get("passed") is True
        and context.get("context") == ns["MAX_CONTEXT"]
        and baseline.get("generated_ids")
    ):
        raise RuntimeError("readiness requires the current real full-context qualification and generation")

    report: dict[str, Any] = {
        "schema": 1,
        "run_id": ns["RUN_ID"],
        "revision": ns["REV"],
        "checkpoint_sha256": baseline["checkpoint_sha256"],
        "context_limits": ns["CONTEXT_LIMITS"],
        "context_qualification": context,
        "production_certified": False,
        "scope": "four deterministic quality smoke prompts; not a comprehensive quality evaluation",
        "state": "running",
        "cases": [],
    }

    def commit() -> None:
        ns["atomic_json"](work / "readiness.json", report)

    def append(record: dict[str, Any]) -> None:
        report["cases"].append(record)
        commit()
        ns["event"]("readiness.case", **record)

    commit()
    try:
        append(case_record(
            CASES[0], baseline["continuation"], baseline["generated_ids"],
            numerical_parity=True,
            memory_reserve_passed=benchmark["memory_reserve_passed"],
            prefill_and_first_token_wall_ms=baseline["prefill_and_first_token_wall_ms"],
            decode_step_wall_tokens_per_second=baseline["decode_step_wall_tokens_per_second"],
            cache_bytes=baseline["cache_bytes"],
            peak_allocated_bytes=baseline["peak_allocated_bytes"],
        ))
        for case in CASES[1:]:
            append(generate_case(ns, case, ns["MAX_NEW_TOKENS"]))

        results = report["cases"]
        quality = sum(bool(r["answer_passed"]) for r in results)
        report.update(
            state="complete",
            numerical_parity_passed=all(r["numerical_parity"] for r in results),
            memory_reserve_passed=all(r["memory_reserve_passed"] for r in results),
            quality_smoke_passed=quality == len(CASES),
            quality_correct=quality,
            quality_total=len(CASES),
            matched_speedup_passed=benchmark["candidate_speedup_passed"],
            workload_passed=(
                all(r["numerical_parity"] and r["memory_reserve_passed"] for r in results)
                and quality == len(CASES)
            ),
        )
        commit()
        ns["event"]("readiness.complete", **report)
        return report
    except BaseException as exc:
        report.update(state="failed", error=type(exc).__name__, workload_passed=False)
        commit()
        raise
