"""Bulk operator-only qualification from an immutable git revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--target", choices=("cpu", "tpu"), default="tpu")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", args.revision + "^{commit}"],
        text=True,
    ).strip()
    if revision != args.revision:
        raise RuntimeError("Qualification requires an exact full commit SHA")
    root = Path(tempfile.mkdtemp(prefix="iq-bulk-qualification-"))
    source = root / "source"
    source.mkdir()
    archive = root / "source.tar"
    with archive.open("wb") as f:
        subprocess.run(
            ["git", "-C", str(args.repo), "archive", "--format=tar", revision],
            check=True, stdout=f,
        )
    with tarfile.open(archive) as package:
        package.extractall(source, filter="data")
    archive.unlink()
    script = source / "diagnostics/rmsnorm/analyze.py"
    print("SOURCE:", revision, "TARGET:", args.target, "LOGS:", root, flush=True)

    jobs = [(gate, "--gate", gate) for gate in
            ("precision", "bc", "residual", "mamba", "csa", "hca")]
    jobs += [(variant, "--precision", variant) for variant in
             ("production", "fp32", "fp64", "fp64_rne")]

    def run(job):
        name, flag, value = job
        env = os.environ.copy()
        env["PYTHONPATH"] = str(source)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_TPU_TIER2_COMPILATION_CACHE"] = "disabled"
        env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = str(root / ("cache-" + name))
        log = root / (name + ".log")
        print("START", name, flush=True)
        try:
            with log.open("w") as f:
                result = subprocess.run(
                    [sys.executable, "-B", "-u", str(script), "--target",
                     args.target, flag, value],
                    cwd=source, env=env, stdout=f, stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        except OSError as exc:
            print("START FAILED", name, str(exc), flush=True)
            code = 125
        lines = log.read_text(errors="replace").splitlines() if log.exists() else []
        tail = [line for line in lines if not line.startswith(("I0000", "W0000"))][-25:]
        print("\n".join([f"END {name} exit={code}", *tail]), flush=True)
        return name, code

    # A single chip must not run multiple TPU owners at once.
    with ThreadPoolExecutor(max_workers=1 if args.target == "tpu" else 2) as pool:
        results = dict(pool.map(run, jobs))
    required = ("precision", "bc", "residual", "mamba", "csa", "hca", "production")
    report = {"revision": revision, "target": args.target,
              "results": results, "required": required,
              "required_passed": all(results[name] == 0 for name in required),
              "all_passed": all(code == 0 for code in results.values())}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("BULK REPORT", json.dumps(report, indent=2), "LOGS:", root, flush=True)
    if not report["required_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
