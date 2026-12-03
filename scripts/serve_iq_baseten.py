"""Cloud-only Baseten adapter for the current Mocha IQ checkpoint.

No donor model substitutions, random weights, or CPU/SISO fallback.
The pinned artifact inventory is checked before model loading.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading

BUCKET = "hf://buckets/kofecheckmate/mocha"
TOKENIZER = "unsloth/Meta-Llama-3.1-8B"
TOKENIZER_REVISION = "e9a141a2091ea561b96483212645a2a05e6f99fc"
INDEX_SHA256 = "0154a99903ea86daea357f855ee24ae10e430e2adda022f2a6843476eaaa6128"
ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LAYERS = {"mamba3": 32, "csa": 12, "hca": 12, "moe": 24}


def parse_checksums(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        digest, name = line.split()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid checkpoint checksum")
        if not re.fullmatch(r"model-[a-z]+(?:-[0-9]{3})?\.safetensors", name):
            raise ValueError("Invalid checkpoint shard name")
        if name in result:
            raise ValueError("Duplicate checkpoint shard")
        result[name] = digest
    if len(result) != 82:
        raise ValueError("Expected precisely 82 Mocha shards")
    return result


def validate_config(config: dict, manifest: dict) -> None:
    model = config["model"]
    moe = config["stable_moe"]
    if (
        model["vocab_size"] != 128256
        or model["hidden_size"] != 4096
        or model["num_hidden_layers"] != 80
        or Counter(config["schedule"]["layers"]) != EXPECTED_LAYERS
        or config["mamba3"]["mimo_rank"] != 4
        or config["mamba3"]["num_layers"] != 32
        or config["moe_variant"] != "stable_latent"
        or moe["num_experts"] != 32
        or moe["top_k"] != 8
    ):
        raise RuntimeError("Mocha architecture/tokenizer contract mismatch")
    foundation = manifest["foundation"]
    if (
        foundation["repo"] != "state-spaces/mamba3-mimo-1.5b"
        or foundation["revision"] != "bc6b5d0f7994fe4cb3478242e92da8daf9ee29ec"
        or manifest["recipient_config_fingerprint"]
        != "9cba3cfd5aded22306a1c3f52f9096b70c96fb18a87929daeafe7e4c47542611"
    ):
        raise RuntimeError("Mocha checkpoint provenance mismatch")
    if manifest["calibration_mode"] != "weight_only":
        raise RuntimeError("Unexpected checkpoint revision; review before deployment")


def validate_index(raw: bytes, checksums: dict[str, str]) -> None:
    if sha256(raw).hexdigest() != INDEX_SHA256:
        raise RuntimeError("Mocha checkpoint index changed")
    mapping = json.loads(raw)["weight_map"]
    if not isinstance(mapping, dict) or not mapping or set(mapping.values()) != set(checksums):
        raise RuntimeError("Mocha shard inventory mismatch")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def fetch_shard(fs, target: Path, expected: str) -> None:
    if target.is_file() and file_hash(target) == expected:
        return
    temp = target.with_suffix(".partial")
    digest = sha256()
    try:
        with fs.open(f"{BUCKET}/{target.name}", "rb", block_size=8 * 1024**2) as source, temp.open("wb") as output:
            while chunk := source.read(8 * 1024**2):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch: {target.name}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def prepare_artifacts(token: str, root: Path, tokenizer: Path) -> None:
    from huggingface_hub import HfFileSystem, snapshot_download

    fs = HfFileSystem(token=token)
    root.mkdir(parents=True, exist_ok=True)
    checksums = parse_checksums(
        (ROOT / "deploy/baseten_iq/checkpoint.sha256").read_text()
    )
    metadata = {}
    for name in ("iq_config.json", "transplant_manifest.json", "model.safetensors.index.json"):
        with fs.open(f"{BUCKET}/{name}", "rb") as stream:
            metadata[name] = stream.read()
    validate_config(json.loads(metadata["iq_config.json"]), json.loads(metadata["transplant_manifest.json"]))
    validate_index(metadata["model.safetensors.index.json"], checksums)
    for name, raw in metadata.items():
        (root / name).write_bytes(raw)
    for i, (name, digest) in enumerate(checksums.items(), 1):
        fetch_shard(fs, root / name, digest)
        print(f"IQ: verified shard {i}/{len(checksums)}", flush=True)
    snapshot_download(
        repo_id=TOKENIZER,
        revision=TOKENIZER_REVISION,
        token=token,
        local_dir=tokenizer,
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                        "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
                        "config.json"],
    )


def main() -> None:
    if not os.environ.get("BT_MODEL_DEPLOYMENT_ID"):
        raise RuntimeError("Baseten cloud deployment required")
    from scripts import serve_iq_hf
    from scripts.iq_hf_inference import SMOKE_PROMPT, check_generation_smoke

    token = Path("/secrets/hf_access_token").read_text().strip()
    if not token:
        raise RuntimeError("Baseten hf_access_token secret is empty")
    root = Path(os.environ["IQ_CHECKPOINT_DIR"])
    tokenizer_path = Path(os.environ["IQ_TOKENIZER_DIR"])
    prepare_artifacts(token, root, tokenizer_path)
    tokenizer, model = serve_iq_hf.build_model()
    # Readiness requires an actual generated answer, not just loaded weights.
    answer, _, _, _ = serve_iq_hf.generate(
        tokenizer, model, [{"role": "user", "content": SMOKE_PROMPT}], 8
    )
    passed, reason = check_generation_smoke(answer)
    if not passed:
        raise RuntimeError(f"MODEL_QUALITY_FAILURE ({reason}): {answer[:120]!r}")
    print("IQ: arithmetic canary passed (not general quality certification)", flush=True)
    handler = serve_iq_hf.create_handler(tokenizer, model)
    lock = threading.Lock()

    class SerialInferenceHandler(handler):
        def do_POST(self):
            with lock:
                super().do_POST()

    port = int(os.environ.get("IQ_SERVER_PORT", "8000"))
    if port != 8000:
        raise RuntimeError("Unexpected Baseten server port")
    with ThreadingHTTPServer(("0.0.0.0", port), SerialInferenceHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
