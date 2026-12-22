from pathlib import Path
import os
import subprocess
import sys
import tempfile
import py_compile

repo = Path("/content/IQ-inference-b64326a")
revision = "339191ac561f749af49851139602076d79303ba8"
source_revision = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
).strip()
print("ACTUAL IQ SOURCE:", source_revision, flush=True)
assert not subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain"], text=True
).strip(), "IQ checkout is not clean"
root = Path(tempfile.mkdtemp(prefix="iq-exact-qualification-"))
subprocess.run(
    ["git", "-C", str(repo), "fetch", "--no-tags", "origin",
     "refs/heads/ci/iq-rmsnorm-static-qualification"],
    check=True,
)
for name in ("analyze.py", "exact_oracle.py", "fp64_rounding.py"):
    code = subprocess.check_output(
        ["git", "-C", str(repo), "show",
         f"{revision}:diagnostics/rmsnorm/{name}"]
    )
    target = root / name
    target.write_bytes(code)
    py_compile.compile(str(target), doraise=True)

results = {}
for variant in ("fp32", "fp64", "fp64_rne"):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = str(root / variant)
    log = root / f"{variant}.log"
    print("QUALIFYING:", variant, flush=True)
    with log.open("w") as f:
        p = subprocess.Popen(
            [sys.executable, "-B", "-u", str(root / "analyze.py"),
             "--target", "tpu", "--precision", variant],
            cwd=repo, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        if p.stdout is None:
            raise RuntimeError("Worker stdout unavailable")
        for line in p.stdout:
            f.write(line)
            f.flush()
            if not line.startswith(("I0000", "W0000")):
                print(line, end="", flush=True)
        results[variant] = p.wait()
print("EXIT CODES:", results)
print("LOG DIRECTORY:", root)
