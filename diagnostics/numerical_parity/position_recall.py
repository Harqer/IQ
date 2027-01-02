"""TPU-preferred, CPU-compatible paired next-token recall diagnostic. No training or publication.

From repo root: python -m diagnostics.numerical_parity.position_recall
Requires read access to the IQ bucket and pinned foundation/tokenizer.
"""

import argparse
import gc
import itertools
import json
import random
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.constants import HF_TOKEN_PATH

from iq_model.state.mamba3_cpu import Mamba3CPU
from iq_runtime.backend import (
    eager_scope,
    hardware_signals,
    initialize,
    precision_probe,
    precision_scope,
)
from iq_runtime.checkpoint import BucketReader
from iq_runtime.config import BUCKET, LAYERS, trained_context
from iq_runtime.model import build_model, path_sha
from iq_runtime.reference_stream import replay

POSITIONS = ("early", "middle", "late")
CPU = torch.device("cpu")
DTYPE = torch.bfloat16


def recall_device():
    tpu, _ = hardware_signals()
    if not tpu:
        return CPU
    acc = initialize("tpu")
    precision_probe(acc.device, backend=None, compute_dtype=DTYPE)
    return acc.device


def cases(tok, length, trials):
    """Move a fixed record among three slots, with identical document tokens."""

    def encode(text):
        return list(tok.encode(text, add_special_tokens=False))

    rng = random.Random(72561)
    filler = encode(
        " The courier checked the register before returning to the office.\n"
    )
    if not filler or length < 256 or trials < 1:
        raise ValueError(
            "Need nonempty filler, at least 256 tokens and a positive trial count"
        )
    for trial in range(trials):
        keys = rng.sample(range(100, 1000), 3)
        values = rng.sample(sorted(set(range(100, 1000)) - set(keys)), 3)
        records = [
            encode(f"\nThe access code for key {k} is {v}.\n")
            for k, v in zip(keys, values, strict=True)
        ]
        question = f"\nWhat is the access code for key {keys[0]}?\nAnswer: "
        suffix = encode(question)
        complete = encode(question + str(values[0]))
        if complete[:-1] != suffix or len(set(map(len, records))) != 1:
            raise ValueError(
                "Tokenizer must support equal records and one-token numeric answers"
            )
        end = length - len(suffix)
        width = len(records[0])
        base = (filler * (1 + end // len(filler)))[:end]
        # Use identical filler at all three slots; only the records are permuted.
        starts = [
            length // 10,
            (length - width) // 2,
            min(9 * length // 10, end - width),
        ]
        if (
            starts[-1] + width > end
            or min(b - a for a, b in itertools.pairwise(starts)) < width
        ):
            raise ValueError("Records overlap")
        for shift, name in enumerate(POSITIONS):
            ids = base.copy()
            for i, start in enumerate(starts):
                ids[start : start + width] = records[(i - shift) % 3]
            yield trial, name, starts[shift], ids + suffix, complete[-1]


def restore_foundation(model, weights, layers):
    """Replace only the six IQ mixers with the original, not zeroed, MIMO weights.

    The resulting model must be evaluated through replay with no attention
    slots, never through the schema-11 Model.forward.
    """
    config = model.blocks[0].mixer.config
    for layer in layers:
        block = model.blocks[layer - 1]
        prefix = f"backbone.layers.{layer - 1}.mixer."
        mixer = Mamba3CPU(config, layer_idx=layer - 1, dtype=DTYPE, device=CPU)
        mixer.core.load_state_dict(
            {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)},
            strict=True,
        )
        block.mixer = mixer.eval().requires_grad_(False).to(model.embedding.device)
    if not all(isinstance(b.mixer, Mamba3CPU) for b in model.blocks):
        raise RuntimeError("Baseline contains a non-Mamba mixer")


@torch.inference_mode()
def predict(model, layers, ids):
    # Match the reference precision: FP32 attention parameters under BF16
    # autocast, with the SSD and sensitive reductions explicitly in FP32.
    device = model.embedding.device
    with (
        eager_scope(device),
        precision_scope(device),
        torch.autocast(device.type, dtype=DTYPE),
    ):
        logits, _, _ = replay(model, ids, DTYPE, layers)
    if logits.device != device:
        raise RuntimeError("Recall logits on unexpected device")
    return int(logits.float().cpu().argmax())


def compare(model, tok, weights, length, trials):
    rows = list(cases(tok, length, trials))
    totals = {}
    for label, layers in (("IQ", LAYERS), ("Mamba", ())):
        if not layers:
            restore_foundation(model, weights, LAYERS)
        device = model.embedding.device
        if any(t.device != device for t in (*model.parameters(), *model.buffers())):
            raise RuntimeError(f"{label} has mixed device placement")
        counts = dict.fromkeys(POSITIONS, 0)
        for trial, pos, offset, ids, answer in rows:
            chosen = predict(model, layers, ids)
            counts[pos] += int(chosen == answer)
            print(
                json.dumps(
                    {
                        "model": label,
                        "trial": trial,
                        "position": pos,
                        "offset": offset,
                        "length": len(ids),
                        "expected": answer,
                        "predicted": chosen,
                        "correct": chosen == answer,
                    }
                ),
                flush=True,
            )
        totals[label] = counts
    return {
        "correct": totals,
        "per_position": trials,
        "middle_delta_correct": totals["IQ"]["middle"] - totals["Mamba"]["middle"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if args.trials < 1 or args.length < 256:
        parser.error("Need length >= 256 and trials >= 1")
    token_path = Path(HF_TOKEN_PATH)
    token = token_path.read_text().strip() if token_path.is_file() else None
    if not token:
        raise RuntimeError("Sign in to Hugging Face with read access to " + BUCKET)
    api = HfApi(token=token)
    if api.whoami()["name"] != BUCKET.split("/")[0]:
        raise RuntimeError("Use the checkpoint owner's Hugging Face login")
    manifest = BucketReader(api).select_inference(11)
    print(
        "Verified schema 11 manifest",
        manifest["step"],
        manifest["training_sha256"],
        flush=True,
    )
    device = recall_device()
    print("Recall runtime:", device, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        api.download_bucket_files(
            BUCKET, files=[(manifest["path"], str(path))], raise_on_missing_files=True
        )
        if path_sha(path) != manifest["training_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if any(state[k] != manifest[k] for k in ("schema", "step", "tokens_seen")):
            raise ValueError("Checkpoint metadata mismatch")
        if "config" not in state:
            state["config"] = state["configuration"]
        model, tok, cfg, artifacts = build_model(
            state,
            device,
            DTYPE,
            target=device.type,
            token=token,
            artifact_path=Path(tmp) / "artifacts.json",
            mode="inference",
        )
        del state
        gc.collect()
        configs = [model.blocks[i - 1].mixer.core.config for i in LAYERS]
        if (
            args.length > min(c.max_position_embeddings for c in configs)
            or len(tok) != model.vocab_size
        ):
            raise ValueError("Outside model limits")
        print(
            json.dumps(
                {
                    "artifacts": artifacts,
                    "trained_length": trained_context(manifest["step"]),
                    "top_k": [c.index_topk for c in configs],
                    "torch": torch.__version__,
                }
            ),
            flush=True,
        )
        foundation = hf_hub_download(
            cfg["foundation"],
            "pytorch_model.bin",
            revision=cfg["foundation_revision"],
            token=token,
        )
        if path_sha(foundation) != artifacts["foundation_weights_sha256"]:
            raise ValueError("Foundation changed")
        raw = torch.load(foundation, map_location="cpu", mmap=True, weights_only=True)
        report = compare(
            model, tok, raw.get("state_dict", raw), args.length, args.trials
        )
        print("Paired recall pilot, not a benchmark verdict:", json.dumps(report))


if __name__ == "__main__":
    main()
