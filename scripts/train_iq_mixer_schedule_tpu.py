"""TPU-only exploratory mixer-replacement schedule search; no GLM donor.

Train new CSA/HCA mixers on frozen teacher activations, then rank composed
models on unseen sequences. Uses the reference MIMO equations, not the
official CUDA kernel. No claim of kernel parity or global optimality.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
import torch_tpu
import importlib.metadata as metadata
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iq_model.attention.compressed import (
    CompressedContextConfig, CompressedSparseContextAttention,
    HeavilyCompressedContextAttention,
)

MODEL = "state-spaces/mamba3-mimo-1.5b"
REV = "bc6b5d0f7994fe4cb3478242e92da8daf9ee29ec"
SHA = "139c09e9728d1f10ac7f4354d2ae29aaca41851a954aedd8f6728c05aeb6c744"
TOKENIZER = "unsloth/Meta-Llama-3.1-8B"
TOKENIZER_REV = "e9a141a2091ea561b96483212645a2a05e6f99fc"

def schedule(stride, offset, first="csa"):
    return {i: first if j % 2 == 0 else ("hca" if first == "csa" else "csa")
            for j, i in enumerate(range(offset, 25, stride))}

CANDIDATES = {
    "fourth_csa": schedule(4, 4),
    "fourth_hca": schedule(4, 4, "hca"),
    "fourth_offset2": schedule(4, 2),
    "sixth_control": schedule(6, 6),
    "third_control": schedule(3, 3),
}

def sync():
    torch.accelerator.synchronize()

def get_device():
    device = torch.device("tpu:0")
    probe = torch.ones(2, 2, device=device, requires_grad=True)
    result = probe @ probe
    result.sum().backward()
    sync()
    if result.device.type != "tpu" or probe.grad.device.type != "tpu":
        raise RuntimeError("Real TPU required")
    if result.detach().cpu().tolist() != [[2., 2.], [2., 2.]]:
        raise RuntimeError("TPU forward probe failed")
    if probe.grad.cpu().tolist() != [[4., 4.], [4., 4.]]:
        raise RuntimeError("TPU backward probe failed")
    print("TPU_ACTIVE", device, "torch", torch.__version__,
          "torch_tpu", metadata.version("torch-tpu"),
          "libtpu", metadata.version("libtpu"), flush=True)
    return device

def reference():
    p = ROOT / "experiments/mamba3-csa-hca/iq_mamba3_csa_hca_phase5e/iq_hybrid_cpu.py"
    spec = importlib.util.spec_from_file_location("iq_reference", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def load_foundation():
    path = Path(hf_hub_download(MODEL, "pytorch_model.bin", revision=REV))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise RuntimeError("Original Mamba checkpoint checksum mismatch")
    model, cfg = reference().load_cpu_checkpoint(path)
    if cfg["d_model"] != 2048 or cfg["n_layer"] != 24 or cfg["vocab_size"] != 128256:
        raise RuntimeError("Unexpected original architecture")
    return model.eval()

def load_teacher(device):
    model = load_foundation().to(device)
    if any(p.device.type != "tpu" for p in model.parameters()):
        raise RuntimeError("Pretrained foundation contains off-TPU parameters")
    sync()
    return model.eval()

def tokens(split, tokenizer, count, length):
    # Official disjoint train/validation/test partitions; no train/test reuse.
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    buffer = []
    result = []
    for row in rows:
        buffer.extend(tokenizer.encode(row["text"] + "\n", add_special_tokens=False))
        while len(buffer) >= length + 1:
            result.append(torch.tensor(buffer[:length+1], dtype=torch.long))
            del buffer[:length+1]
            if len(result) == count:
                return result
    raise RuntimeError("Not enough tokens")

def mixer(kind, length, seed):
    torch.manual_seed(seed)
    # Explicit experimental dimensions; fixed across all candidate schedules.
    config = CompressedContextConfig(
        hidden_size=2048, num_attention_heads=16, head_dim=128,
        q_lora_rank=512, partial_rotary_dim=64, max_position_embeddings=length,
        sliding_window=128, csa_compress_rate=4, hca_compress_rate=128,
        o_groups=4, o_lora_rank=256, index_n_heads=8, index_head_dim=128,
        index_topk=16, direct_token_indexer=False,
    )
    cls = CompressedSparseContextAttention if kind == "csa" else HeavilyCompressedContextAttention
    return cls(config)

def replacement(module, z):
    # Single unpadded document, same positions as Mamba. Use the repository's
    # exact segment computation to avoid dynamic host-side segment extraction.
    pos = torch.arange(z.shape[1], device=z.device)
    return torch.stack([module._forward_segment(row, pos) for row in z])

def indexer_loss(module, z):
    # Hard top-k has no useful gradient for the selector. Distill the selector
    # from the module's detached full compressed attention score distribution.
    # This is a self-distillation target, not GLM or Mamba attention weights.
    losses = []
    for row in z:
        pos = torch.arange(row.shape[0], device=row.device)
        qres = module.q_a_norm(module.q_a_proj(row))
        scores, valid = module._index_scores(row, qres, pos)
        with torch.no_grad():
            q = module.q_b_proj(qres).view(row.shape[0], module.config.num_attention_heads, module.config.head_dim)
            if module.config.normalize_query_output:
                q = module.q_b_norm(q)
            q = module._rope(q, pos)
            k = module._compress_main(row, pos)
            target = torch.einsum("thd,sd->ths", q.float(), k.float()) * module.scale
            target = target.masked_fill(~valid[:, None, :], -1e4)
            teacher = target.softmax(-1).mean(1)
        student = scores.masked_fill(~valid, -1e4).log_softmax(-1)
        rows = valid.any(-1).float()
        loss = -(teacher * student).sum(-1)
        losses.append((loss * rows).sum() / rows.sum().clamp_min(1))
    return torch.stack(losses).mean()

@torch.no_grad()
def forward(model, ids, replacements=None, capture=None):
    replacements = replacements or {}
    x = model.backbone.embedding(ids)
    residual = None
    for number, block in enumerate(model.backbone.layers, 1):
        residual = x if residual is None else x + residual
        z = block.norm(residual)
        if number in replacements:
            mixed = replacement(replacements[number], z)
        else:
            mixed = block.mixer(z)
        # Preserve original residual and gated MLP semantics exactly.
        if capture is not None and number in capture:
            capture[number].append((z.cpu(), mixed.cpu()))
        residual = residual + mixed
        x = block.mlp(block.norm2(residual))
        sync()
    logits = model.lm_head(model.backbone.norm_f(x + residual))
    sync()
    return logits

@torch.no_grad()
def evaluate(model, data, device, replacements):
    total = 0.0
    start = time.monotonic()
    for ids in data:
        ids = ids.unsqueeze(0).to(device)
        logits = forward(model, ids[:, :-1], replacements)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        sync()
        value = loss.cpu().item()
        if not math.isfinite(value):
            raise RuntimeError("Non-finite held-out language loss")
        total += value
    nll = total / len(data)
    return {"nll": nll, "perplexity": math.exp(min(nll, 100)),
            "seconds": time.monotonic() - start, "sequences": len(data)}

def train_one(kind, layer, examples, args, device, save_path):
    module = mixer(kind, args.length, args.seed + layer).to(device)
    opt = torch.optim.AdamW(module.parameters(), lr=args.lr)
    module.train()
    for epoch in range(args.epochs):
        for z, target in examples:
            z, target = z.to(device), target.to(device)
            opt.zero_grad(set_to_none=True)
            predicted = replacement(module, z)
            loss = (predicted.float()-target.float()).square().mean() / target.float().square().mean().clamp_min(1e-8)
            if kind == "csa":
                loss = loss + 0.1 * indexer_loss(module, z)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            opt.step()
            sync()
        value = loss.detach().cpu().item()
        if not math.isfinite(value):
            raise RuntimeError("Nonfinite replacement training loss")
        print("TRAIN", layer, kind, epoch+1, value, flush=True)
    torch.save({k: v.detach().cpu() for k,v in module.state_dict().items()}, save_path)
    del module, opt
    sync()

def load_candidate(schedule_, args, device, out):
    result = {}
    for layer, kind in schedule_.items():
        m = mixer(kind, args.length, args.seed+layer)
        m.load_state_dict(torch.load(out / f"layer-{layer}-{kind}.pt", weights_only=True), strict=True)
        result[layer] = m.to(device).eval()
    sync()
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("/content/iq-schedule-results"))
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--test", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-relative-ppl", type=float, default=1.10)
    args = p.parse_args()
    if args.length < 256 or args.length % 128 or min(args.train,args.validation,args.test,args.epochs) <= 0:
        raise ValueError("Use >=256 tokens, multiples of 128, nonempty splits")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "RUNNING", "backend": "torch_tpu", "native_cuda_parity_verified": False,
              "global_optimality_verified": False, "foundation": MODEL, "revision": REV,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REV,
              "candidates": CANDIDATES, "scores": {}, "settings": vars(args)}
    def save_report():
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    save_report()
    try:
        device = get_device()
        torch.manual_seed(args.seed)
        tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REV)
        if len(tok) != 128256 or any(tok.convert_tokens_to_ids(k) != v for k,v in {
                "<|begin_of_text|>":128000, "<|end_of_text|>":128001, "<|eot_id|>":128009}.items()):
            raise RuntimeError("Wrong tokenizer")
        teacher = load_teacher(device)
        train = tokens("train", tok, args.train, args.length)
        validation = tokens("validation", tok, args.validation, args.length)
        locked = tokens("test", tok, args.test, args.length)
        all_pairs = sorted({(i,k) for s in CANDIDATES.values() for i,k in s.items()})
        captures = {i: [] for i,_ in all_pairs}
        for i, seq in enumerate(train, 1):
            forward(teacher, seq[:-1].unsqueeze(0).to(device), capture=captures)
            print("CAPTURE", i, "/", len(train), flush=True)
        for i,k in all_pairs:
            train_one(k, i, captures[i], args, device, out / f"layer-{i}-{k}.pt")
        del captures
        report["baseline_validation"] = evaluate(teacher, validation, device, {})
        for name, sch in CANDIDATES.items():
            modules = load_candidate(sch,args,device,out)
            score = evaluate(teacher, validation, device, modules)
            report["scores"][name] = score
            print("VALIDATION", name, score, flush=True)
            del modules
            sync()
            save_report()
        winner = min(report["scores"], key=lambda n: report["scores"][n]["nll"])
        report["winner_on_validation"] = winner
        report["baseline_locked"] = evaluate(teacher,locked,device,{})
        modules = load_candidate(CANDIDATES[winner],args,device,out)
        report["winner_locked"] = evaluate(teacher,locked,device,modules)
        ratio = report["winner_locked"]["perplexity"]/report["baseline_locked"]["perplexity"]
        report["locked_relative_ppl"] = ratio
        report["language_retention_gate_passed"] = ratio <= args.max_relative_ppl
        if ratio <= args.max_relative_ppl:
            torch.save({"foundation":MODEL, "revision":REV, "tokenizer":TOKENIZER,
                        "tokenizer_revision":TOKENIZER_REV,
                        "schedule": CANDIDATES[winner], "sequence_length":args.length,
                        "replacement_state_dicts": {i:{k:v.detach().cpu() for k,v in m.state_dict().items()} for i,m in modules.items()},
                        "experimental": True, "native_cuda_parity_verified":False}, out/"candidate.pt")
            report["status"] = "PILOT_CANDIDATE_LANGUAGE_GATE_PASSED"
        else:
            report["status"] = "REJECTED_LANGUAGE_REGRESSION"
    except BaseException as e:
        report.update(status="FAILED", error=repr(e))
        raise
    finally:
        save_report()

if __name__ == "__main__":
    main()
