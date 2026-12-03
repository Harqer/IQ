#!/usr/bin/env python3
"""Colab TPU inference for the composed IQ architecture. No baseline mode."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import time
import traceback

from train_iq_mixer_schedule_tpu import (
    torch,AutoTokenizer,TOKENIZER,TOKENIZER_REV,MODEL,REV,
    get_device,load_foundation,mixer,sync,
)
from iq_model.mamba_hybrid_runtime import MambaHybridLM,MIXER_LAYOUT,ATTENTION_LAYERS

@torch.no_grad()
def generate(model,tok,prompt,device,count):
    ids=tok.encode(prompt,add_special_tokens=True)
    if not ids or len(ids)+count>model.max_context:
        raise ValueError("Prompt plus generated tokens exceeds model context")
    print("PROMPT",repr(prompt),"tokens",len(ids),flush=True)
    start=time.monotonic()
    # Only real prompt tokens; no right padding or replay of the prompt at decode.
    logits,cache=model.prefill(torch.tensor([ids],device=device))
    sync()
    prefill_seconds=time.monotonic()-start
    print("PREFILL_COMPLETE",round(prefill_seconds,3),flush=True)
    if logits.device.type!="tpu" or not torch.isfinite(logits).all().item():
        raise RuntimeError("Invalid TPU logits after prefill")
    new=[]
    decode_start=time.monotonic()
    for i in range(count):
        token=int(logits[0,-1].argmax().item())
        new.append(token)
        print("TOKEN",i+1,token,repr(tok.decode(new)),flush=True)
        if token in (128001,128009) or i+1==count:
            break
        logits,cache=model.decode(torch.tensor([[token]],device=device),cache)
    sync()
    elapsed=time.monotonic()-start
    return {"text":tok.decode(new,skip_special_tokens=True),"token_ids":new,
            "prefill_seconds":prefill_seconds,"decode_seconds":time.monotonic()-decode_start,
            "total_seconds":elapsed,"cached_tokens":cache.length,
            "layers":list(MIXER_LAYOUT)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--prompt",default="Two plus two equals")
    p.add_argument("--max-new-tokens",type=int,default=8,choices=range(1,33))
    p.add_argument("--eval-suite",action="store_true",help="Run additional prompt and retrieval checks after custom generation")
    a=p.parse_args()
    if a.checkpoint and not a.checkpoint.is_file():
        p.error("Checkpoint must be a weights file; text belongs in --prompt")
    a.output.mkdir(parents=True,exist_ok=False)
    report={"status":"RUNNING","backend":"torch_tpu","layout":list(MIXER_LAYOUT),
            "native_cuda_parity_verified":False,"semantic_quality_verified":False,
            "global_optimality_verified":False,"results":{}}
    def write():
        (a.output/"inference_report.json").write_text(json.dumps(report,indent=2))
    write()
    try:
        capacity=256
        state=None
        if a.checkpoint:
            ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
            expected={"foundation":MODEL,"revision":REV,"tokenizer":TOKENIZER,
                      "tokenizer_revision":TOKENIZER_REV}
            if any(ck.get(k)!=v for k,v in expected.items()):
                raise ValueError("Checkpoint foundation/tokenizer mismatch")
            if {int(n):kind for n,kind in ck["schedule"].items()}!=ATTENTION_LAYERS:
                raise ValueError("Checkpoint architecture mismatch")
            capacity=int(ck["sequence_length"])
            if capacity<256:
                raise ValueError("Checkpoint context too short")
            state=ck["replacement_state_dicts"]
        report["weights"]="fresh_untrained_mixers" if state is None else "loaded_replacement_weights"
        device=get_device()
        tok=AutoTokenizer.from_pretrained(TOKENIZER,revision=TOKENIZER_REV)
        if len(tok)!=128256 or tok.convert_tokens_to_ids("<|eot_id|>")!=128009:
            raise ValueError("Tokenizer mismatch")
        print("LOADING FOUNDATION",MODEL,flush=True)
        foundation=load_foundation()
        replacements={}
        for n,k in ATTENTION_LAYERS.items():
            m=mixer(k,capacity,123+n)
            if state is not None:
                m.load_state_dict(state[n] if n in state else state[str(n)],strict=True)
            replacements[n]=m
        # Replace the mixer modules at construction. Discard removed MIMO
        # weights before transferring the actual hybrid model to the TPU.
        model=MambaHybridLM(foundation,replacements,capacity).eval()
        del foundation,replacements,state
        print("TRANSFERRING HYBRID TO TPU",flush=True)
        model.to(device)
        sync()
        if any(p.device.type!="tpu" for p in model.parameters()):
            raise RuntimeError("Model contains off-device parameters")
        print("MODEL_READY",len(model.layers)," ".join(MIXER_LAYOUT),flush=True)
        # Layer hooks for one prefill only: no per-layer sync or tensor copy.
        calls=[]
        handles=[layer.mixer.core.out_proj.register_forward_hook(
            lambda _m,_a,_y,n=n:calls.append(n)) if kind=="mimo" else
            layer.mixer.core.output.register_forward_hook(
            lambda _m,_a,_y,n=n:calls.append(n))
            for n,(layer,kind) in enumerate(zip(model.layers,MIXER_LAYOUT),1)]
        try:
            result=generate(model,tok,a.prompt,device,a.max_new_tokens)
        finally:
            for handle in handles:
                handle.remove()
        seen=list(dict.fromkeys(calls))
        if seen!=list(range(1,25)):
            raise RuntimeError("Not all 24 mixer modules executed in layer order")
        report["executed_mixer_layers"]=seen
        report["results"]["custom"]=result
        report["status"]="HYBRID_GENERATION_COMPLETE"
        write()
        if a.eval_suite:
            cases=[("capital","The capital of France is",r"^\s*Paris\b"),
                   ("arithmetic","Two plus two equals",r"^\s*(?:4|four)\b"),
                   ("continuation","The sun rose over the mountains and",None)]
            for name,prompt,pattern in cases:
                value=result.copy() if prompt==a.prompt else generate(model,tok,prompt,device,a.max_new_tokens)
                if pattern:
                    value["passed"]=bool(re.search(pattern,value["text"],re.I))
                report["results"][name]=value
                write()
            # Two independent values detect constant-answer shortcuts.
            for color in ("blue","green"):
                prefix=tok.encode(f"The secret code is {color}. "+"A quiet day passed. "*100,add_special_tokens=True)[:200]
                prefix+=tok.encode(" The secret code is",add_special_tokens=False)
                prompt=tok.decode(prefix,skip_special_tokens=True)
                if len(tok.encode(prompt,add_special_tokens=True))<128:
                    raise RuntimeError("Retrieval must exercise compressed history")
                value=generate(model,tok,prompt,device,1)
                value["expected"]=color
                value["passed"]=bool(re.search(r"^\s*"+color+r"\b",value["text"],re.I))
                report["results"]["retrieval_"+color]=value
                write()
            checks=[v["passed"] for v in report["results"].values() if "passed" in v]
            report["status"]="HYBRID_SMOKE_PASSED" if all(checks) else "HYBRID_LANGUAGE_SMOKE_FAILED"
    except BaseException as exc:
        report.update(status="FAILED",error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        write()
        print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
