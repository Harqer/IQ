#!/usr/bin/env python3
"""Real TPU text-generation smoke for the 24-block IQ mixer replacement model.

No GLM donor, emulation, toy tensors substituted for model inference, or CPU
fallback. Fresh mixers are explicitly untrained. Optional calibration creates
an experimental checkpoint; it is not a certified language-quality result.
"""
from __future__ import annotations
import argparse
import json
import re
import traceback
from pathlib import Path
from types import SimpleNamespace
import time

from train_iq_mixer_schedule_tpu import (
    torch, F, AutoTokenizer, TOKENIZER, TOKENIZER_REV, MODEL, REV,
    get_device, load_teacher, mixer, replacement, sync, tokens, train_one,
    forward, CANDIDATES,
)

REQUIRED_SCHEDULE = {4:"csa",8:"hca",12:"csa",16:"hca",20:"csa",24:"hca"}
EXPECTED_LAYERS = [[n,REQUIRED_SCHEDULE.get(n,"mimo")] for n in range(1,25)]

def require_hybrid(modules):
    if {n:m.mode for n,m in modules.items()} != REQUIRED_SCHEDULE:
        raise RuntimeError("Required CSA/HCA mixer schedule missing or incorrect")
    for n,m in modules.items():
        if not all(p.device.type == "tpu" for p in m.parameters()):
            raise RuntimeError(f"Replacement mixer {n} is not entirely on TPU")

PROMPTS = [
    ("capital", "The capital of France is", "Paris"),
    ("arithmetic", "Two plus two equals", "4"),
    ("continuation", "The sun rose over the mountains and", None),
]

@torch.no_grad()
def next_logits(model, ids, modules, device, capacity):
    require_hybrid(modules)
    if not ids or len(ids) > capacity:
        raise ValueError("Prompt outside fixed TPU context")
    # Right padding preserves prefix causality; use fixed shapes to limit
    # recompilation. EOS padding is never included in selected logits.
    padded = torch.tensor([ids + [128001] * (capacity-len(ids))],
                          dtype=torch.long, device=device)
    x = model.backbone.embedding(padded)
    residual = None
    executed = []
    for n, block in enumerate(model.backbone.layers, 1):
        residual = x if residual is None else x + residual
        z = block.norm(residual)
        if n in modules:
            mixed = replacement(modules[n], z)
            sync()
            if mixed.shape != z.shape or mixed.device.type != "tpu":
                raise RuntimeError(f"Invalid replacement output at layer {n}")
            if not torch.isfinite(mixed).all().cpu().item():
                raise RuntimeError(f"Nonfinite replacement output at layer {n}")
            if not (mixed != 0).any().cpu().item():
                raise RuntimeError(f"Zero-output replacement at layer {n}")
            executed.append([n, modules[n].mode])
        else:
            mixed = block.mixer(z)
            executed.append([n, "mimo"])
        residual = residual + mixed
        x = block.mlp(block.norm2(residual))
        sync()
    at = torch.tensor([[[len(ids)-1]]], dtype=torch.long, device=device)
    last = (x + residual).gather(1, at.expand(1, 1, x.shape[-1]))
    logits = model.lm_head(model.backbone.norm_f(last))[0,0].float()
    sync()
    if logits.device.type != "tpu":
        raise RuntimeError("LM head output is not on TPU")
    logits = logits.cpu()
    if logits.numel() != 128256 or not torch.isfinite(logits).all().item():
        raise RuntimeError("Invalid vocabulary logits")
    if executed != EXPECTED_LAYERS:
        raise RuntimeError("Mandatory 18 MIMO / 3 CSA / 3 HCA execution not observed")
    return logits, executed

def generate(model, tok, prompt, modules, device, capacity, count):
    ids = tok.encode(prompt, add_special_tokens=True)
    new = []
    start = time.monotonic()
    layers = None
    for i in range(count):
        logits, layers = next_logits(model, ids + new, modules, device, capacity)
        token = int(logits.argmax())
        new.append(token)
        print("TOKEN", i+1, token, repr(tok.decode(new)), flush=True)
        if token in (128001,128009):
            break
    return {"text":tok.decode(new,skip_special_tokens=True), "token_ids":new,
            "executed_layers":layers, "seconds":time.monotonic()-start}

def probe(model,tok,modules,device,label,count,custom_prompt=None,progress=None):
    report = {}
    require_hybrid(modules)
    for name,prompt,expected in PROMPTS:
        print("INFERENCE", label, name, prompt, flush=True)
        answer = generate(model,tok,prompt,modules,device,32,count)
        answer["expected"] = expected
        if expected is not None:
            pattern = r"^\s*(?:4|four)\b" if expected == "4" else r"^\s*Paris\b"
            answer["passed"] = bool(re.search(pattern, answer["text"], re.I))
        report[name] = answer
        print("RESULT", label, name, repr(answer["text"]), flush=True)
        if progress: progress(report)
    if custom_prompt:
        print("INFERENCE", label, "custom", custom_prompt, flush=True)
        capacity = next((n for n in (32,64,128,256)
                         if len(tok.encode(custom_prompt,add_special_tokens=True))+count <= n),None)
        if capacity is None:
            raise ValueError("Custom prompt and generation exceed 256 tokens")
        report["custom"] = generate(model,tok,custom_prompt,modules,device,capacity,count)
        print("RESULT", label, "custom", repr(report["custom"]["text"]), flush=True)
        if progress: progress(report)
    # At 256 tokens both compressed history mechanisms have visible entries.
    # Check actual long-prefix logits, not only short-context local attention.
    prefix = tok.encode("The secret code is blue. " + "A quiet day passed. " * 100,
                        add_special_tokens=True)[:200]
    prefix += tok.encode(" The secret code is", add_special_tokens=False)
    if len(prefix) < 128 or len(prefix) > 256:
        raise RuntimeError("Long prefix did not exercise HCA compression")
    long = generate(model,tok,tok.decode(prefix,skip_special_tokens=True),
                    modules,device,256,1)
    long["expected"] = "blue"
    long["passed"] = bool(re.search(r"^\s*blue\b", long["text"], re.I))
    report["long_context_execution"] = long
    if progress: progress(report)
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--prompt",default="")
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--max-new-tokens",type=int,default=3,choices=range(1,9))
    a = p.parse_args()
    if a.checkpoint and not a.checkpoint.is_file():
        p.error(f"Checkpoint must be an existing weights file, not a text prompt: {a.checkpoint!s}. Use --prompt for questions.")
    if a.checkpoint and a.calibrate:
        p.error("Select checkpoint inference or fresh calibration, not both")
    a.output.mkdir(parents=True,exist_ok=False)
    report = {"status":"RUNNING","backend":"torch_tpu","native_cuda_parity_verified":False,
              "semantic_quality_verified":False,"global_optimality_verified":False}
    def write():
        (a.output/"inference_report.json").write_text(json.dumps(report,indent=2))
    write()
    try:
        schedule = REQUIRED_SCHEDULE.copy()
        capacity = 256
        state = None
        if a.checkpoint:
            ck = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
            if any(ck.get(k)!=v for k,v in {"foundation":MODEL,"revision":REV,
                    "tokenizer":TOKENIZER,"tokenizer_revision":TOKENIZER_REV}.items()):
                raise RuntimeError("Wrong foundation/tokenizer checkpoint")
            schedule = {int(n):kind for n,kind in ck["schedule"].items()}
            if schedule != REQUIRED_SCHEDULE:
                raise RuntimeError("Checkpoint must use CSA at 4/12/20 and HCA at 8/16/24")
            capacity = int(ck["sequence_length"])
            if capacity < 256:
                raise RuntimeError("Checkpoint context too short for HCA")
            state = ck["replacement_state_dicts"]
        device = get_device()
        tok = AutoTokenizer.from_pretrained(TOKENIZER,revision=TOKENIZER_REV)
        if len(tok)!=128256 or tok.convert_tokens_to_ids("<|eot_id|>")!=128009:
            raise RuntimeError("Tokenizer contract failed")
        print("LOADING REAL PRETRAINED MODEL",MODEL,REV,flush=True)
        model = load_teacher(device)
        print("MODEL_LOADED",len(model.backbone.layers),model.backbone.embedding.weight.device,flush=True)
        modules = {}
        for n,k in schedule.items():
            m = mixer(k,capacity,123+n)
            if state is not None:
                m.load_state_dict(state[n] if n in state else state[str(n)],strict=True)
            modules[n] = m.to(device).eval()
        sync()
        require_hybrid(modules)
        report["schedule"] = schedule
        report["mandatory_hybrid"] = True
        label = "loaded_trained_overlay" if state is not None else "fresh_untrained_replacements"
        def record(label, results):
            report[label] = results
            write()
        report[label] = probe(model,tok,modules,device,label,a.max_new_tokens,a.prompt,lambda results:record(label,results))
        write()
        if a.calibrate:
            del modules
            cfg = SimpleNamespace(length=256,seed=123,epochs=1,lr=3e-4)
            captures = {n:[] for n in schedule}
            for seq in tokens("train",tok,4,256):
                forward(model,seq[:-1].unsqueeze(0).to(device),capture=captures)
            modules = {}
            for n,k in schedule.items():
                path = a.output/f"layer-{n}-{k}.pt"
                train_one(k,n,captures[n],cfg,device,path)
                m = mixer(k,256,123+n)
                m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
                modules[n]=m.to(device).eval()
            sync()
            require_hybrid(modules)
            label = "calibrated_overlay"
            report[label] = probe(model,tok,modules,device,label,a.max_new_tokens,a.prompt,lambda results:record(label,results))
            torch.save({"foundation":MODEL,"revision":REV,"tokenizer":TOKENIZER,
                "tokenizer_revision":TOKENIZER_REV,"schedule":schedule,"sequence_length":256,
                "experimental":True,"native_cuda_parity_verified":False,
                "replacement_state_dicts":{n:{k:v.detach().cpu() for k,v in m.state_dict().items()} for n,m in modules.items()}},
                a.output/"smoke_calibrated.pt")
        report["architecture_execution_passed"] = True
        report["tested_weight_state"] = label
        report["prompt_checks"] = {k:report[label][k]["passed"] for k in ("capital","arithmetic","long_context_execution")}
        report["status"] = "HYBRID_SMOKE_PASSED" if all(report["prompt_checks"].values()) else "HYBRID_LANGUAGE_SMOKE_FAILED"
        if not all(report["prompt_checks"].values()):
            print("Hybrid executed all layers but failed one or more language checks.",flush=True)
    except BaseException as e:
        report.update(status="FAILED",error=repr(e),traceback=traceback.format_exc())
        raise
    finally:
        write()

if __name__ == "__main__":
    main()
