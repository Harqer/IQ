"""Single public configuration; immutable checkpoint curriculum is separate."""
from dataclasses import dataclass, asdict
from typing import Optional

BUCKET = 'syndicatewaah/iq-mamba3-fused'
REV = '2efd85219b21efd3fd432635113dec48c9e46c74'
FUSED_PREFIX = 'v10-continuation'
PREFIX = 'v11-alternating-csa-hca'
ARCHITECTURE = 'mamba3-mimo-csa-hca-alternating-v1'
SCHEMA = 11
STAGES = ((512,977),(1024,977),(2048,977),(4096,1587))
BATCH = {512:4,1024:2,2048:1,4096:1}
TOTAL = sum(n for _, n in STAGES)
TOKEN_TOTAL = sum(t*n for t,n in STAGES)
CSA_LAYERS = (4,12,20)
HCA_LAYERS = (8,16,24)
LAYERS = tuple(sorted(CSA_LAYERS+HCA_LAYERS))
ATTENTION_MODES = {**dict.fromkeys(CSA_LAYERS,'csa'),**dict.fromkeys(HCA_LAYERS,'hca')}
LEGACY_ROOT_SHA = '314adbadaa8133b22ee19be8d20bf745895e241d1cf271dbd362cb8ef5817712'
MIN_STEP = 1053
KNOWN_MANIFEST_SHA = '6745850f7d44d5f754ec049fb30e8ce3287ea8bf869fda868d5f43dfdb98e570'
# Verified against the donor's row-1058 new-document fingerprint.
# Datasets 4.x and 5.1+ use different streaming shuffle algorithms.
DATASETS_PIN = '5.0.1'
MEMORY_RESERVE_BYTES = 2*1024**3
TPU_ALLOW_EXCESS_PRECISION = False
TPU_PINS = {'torch':'2.13.0','torch_tpu':'0.2.0','libtpu':'0.0.50'}

@dataclass(frozen=True)
class Settings:
    mode: str = 'inference'      # inference | train
    backend: str = 'auto'       # auto | tpu | cuda | cpu_int8
    allow_cpu_int8: bool = True # inference only
    prompt: str = 'The capital of France is'
    max_new_tokens: int = 32
    inference_context_window: Optional[int] = None # requested qualification window; None follows request size
    compile_attention: bool = True # TPU full-graph; T4 uses native ATen CUDA
    compile_mamba_decode: Optional[bool] = None # auto: TPU on; T4 native ATen; parity required
    tpu_deferred_fusion: bool = True
    compile_ssd: bool = True # TPU bounded Mamba prefill, including the SSD contraction
    tpu_attention_precision: str = "HIGHEST" # one precision contract for all compiled inference
    tpu_prefill_tile_tokens: int = 8 # match checkpoint trainer projection geometry by default
    tpu_ssd_chunk_tokens: int = 8 # match checkpoint trainer SSD geometry by default
    prefill_tile_tokens: int = 64 # projection tile; SSD inner scan stays 8
    full_context_test: bool = True
    profile_accelerator: bool = False # optional performance capture, not a numerical gate
    compiler_trace: bool = False # opt-in compiler diagnostics, not a runtime requirement
    persist_inference: bool = False # explicit opt-in to authenticated inference writes
    resume_inference: bool = False
    inference_session: str = "default" # change for a fresh generation of the same prompt
    inference_checkpoint_every_tokens: int = 8
    persist_compiler_cache: bool = False
    compiler_cache_max_mib: int = 512
    evidence_max_mib: int = 512
    reuse_qualification: bool = True
    recalibration_lr: Optional[float] = None # default: saved fused learning rate, with fresh optimizer
    train_rows: Optional[int] = 100 # additional source rows, not optimizer updates; None = finish curriculum
    checkpoint_every_updates: int = 5
    batch_override: Optional[int] = None # None preserves checkpoint curriculum policy
    compile_training_ssd: bool = True # TPU only; T4 uses native ATen CUDA
    publish_training: bool = False # explicitly enable writes before training
    single_writer_confirmed: bool = False # no other runtime may publish to this bucket
    bucket_budget_gib: int = 12 # logical bytes, no automatic deletion
    overflow_retries: int = 3
    datasets_version: str = DATASETS_PIN
    cpu_context_limit: int = 256
    replay_lock: Optional[str] = None
    inference_checkpoint_schema: int = SCHEMA # explicitly choose 10 (fused) or 11 (alternating)
    def __post_init__(self):
        if not isinstance(self.inference_session,str) or not 0<len(self.inference_session)<=128: raise ValueError("invalid inference session name")
        for name in ("persist_inference","resume_inference","persist_compiler_cache","reuse_qualification","profile_accelerator","compiler_trace","compile_attention","compile_ssd"):
            if type(getattr(self,name)) is not bool: raise ValueError(name+" must be bool")
        for name in ("inference_checkpoint_every_tokens","compiler_cache_max_mib","evidence_max_mib"):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0: raise ValueError(name+" must be positive")
        if self.mode not in ('inference','train'): raise ValueError('mode must be inference or train')
        if type(self.inference_checkpoint_schema) is not int or self.inference_checkpoint_schema not in (10,SCHEMA): raise ValueError('inference_checkpoint_schema must be 10 or 11')
        if self.mode=='train' and self.inference_checkpoint_schema!=SCHEMA: raise ValueError('Schema 10 is inference-only on this runtime')
        if self.resume_inference and not self.persist_inference: raise ValueError('Inference resume requires explicit persistence')
        if self.backend not in ('auto','tpu','cuda','cpu_int8'): raise ValueError('invalid backend')
        if type(self.prefill_tile_tokens) is not int or self.prefill_tile_tokens not in (8,16,32,64,128): raise ValueError('prefill_tile_tokens must be 8, 16, 32, 64 or 128')
        if self.tpu_attention_precision != 'HIGHEST': raise ValueError('TPU inference requires a single HIGHEST precision contract')
        if type(self.tpu_prefill_tile_tokens) is not int or self.tpu_prefill_tile_tokens not in (8,16,32,64,128): raise ValueError('invalid TPU projection tile')
        if type(self.tpu_ssd_chunk_tokens) is not int or self.tpu_ssd_chunk_tokens not in (8,16,32) or self.tpu_prefill_tile_tokens<self.tpu_ssd_chunk_tokens: raise ValueError('TPU SSD chunk must be 8, 16 or 32 and fit projection tile')
        if self.compile_mamba_decode is not None and type(self.compile_mamba_decode) is not bool: raise ValueError('compile_mamba_decode must be bool or None')
        if self.recalibration_lr is not None:
            import math
            if isinstance(self.recalibration_lr,bool) or not isinstance(self.recalibration_lr,(int,float)) or not math.isfinite(self.recalibration_lr) or self.recalibration_lr<=0: raise ValueError('invalid recalibration_lr')
        if self.inference_context_window is not None:
            if type(self.inference_context_window) is not int or self.inference_context_window <= 0:
                raise ValueError('inference_context_window must be a positive integer')
            if self.mode != 'inference':
                raise ValueError('inference_context_window is inference-only')
        if self.mode=='train' and self.backend=='cpu_int8': raise ValueError('CPU training is prohibited')
        for name in ('max_new_tokens','checkpoint_every_updates','cpu_context_limit','train_rows','batch_override','bucket_budget_gib','overflow_retries'):
            x=getattr(self,name)
            if x is None and name in ('train_rows','batch_override'): continue
            if type(x) is not int or x<=0: raise ValueError(name+' must be a positive integer')
        if self.mode=='train' and not self.publish_training: raise ValueError('Training publishes verified checkpoints and data-cache blocks; set publish_training=True explicitly')
        if self.mode=='train' and not self.single_writer_confirmed: raise ValueError('Confirm no other runtime is training: single_writer_confirmed=True')
        if not self.datasets_version or not all(x.isdigit() for x in self.datasets_version.split('.')): raise ValueError('datasets_version must be an exact version')
    def public(self): return asdict(self)
    def inference_policy(self,target):
        tpu=target=='tpu'
        native='tpu' if tpu else None
        return dict(prefill_tile_tokens=self.tpu_prefill_tile_tokens if tpu else self.prefill_tile_tokens,
                    ssd_chunk_tokens=self.tpu_ssd_chunk_tokens if tpu else 8,
                    mamba_compile_backend=native if self.compile_mamba_decode is not False else None,
                    compile_backend=native if self.compile_attention else None,
                    mamba_prefill_compile_backend=native if self.compile_ssd else None,
                    attention_precision=self.tpu_attention_precision if tpu else 'HIGHEST',
                    deferred_fusion=tpu and self.tpu_deferred_fusion)

def context(step):
    end=0
    for t,n in STAGES:
        end+=n
        if 0<=step<end:return t,end
    raise ValueError('step outside curriculum')

def positions(step):
    if type(step) is not int or not 0<=step<=TOTAL: raise ValueError('invalid cursor')
    left=step; done=0
    for t,n in STAGES:
        k=min(left,n); done+=k*t; left-=k
    return done

def training_end(step, rows):
    if not 0<=step<=TOTAL: raise ValueError('invalid checkpoint step')
    return TOTAL if rows is None else min(TOTAL,step+rows)


def trained_context(step):
    if not 0<step<=TOTAL: raise ValueError('invalid trained cursor')
    return context(step-1)[0]

def resolve_inference_context(*, trained_tokens: int, positional_limit: int,
                              prompt_tokens: int, new_tokens: int,
                              minimum_window: int = 1,
                              requested_window: Optional[int] = None) -> int:
    """Select a qualification/allocation window without treating training as a ceiling.

    The checkpoint's positional domain is a hard runtime bound, not a proof of
    accuracy. An explicit window selects the length to qualify; without one,
    preserve the trained-window baseline and grow to fit the actual request.
    Memory and numerical admission remain mandatory at the selected length.
    """
    for name, value in (("trained_tokens", trained_tokens), ("positional_limit", positional_limit),
                        ("prompt_tokens", prompt_tokens), ("new_tokens", new_tokens),
                        ("minimum_window", minimum_window)):
        if type(value) is not int or value <= 0:
            raise ValueError(name + " must be a positive integer")
    if requested_window is not None and (type(requested_window) is not int or requested_window <= 0):
        raise ValueError("requested_window must be a positive integer")
    required = max(prompt_tokens + new_tokens, minimum_window)
    window = (max(min(trained_tokens, positional_limit), required)
              if requested_window is None else requested_window)
    if window < required:
        raise ValueError(f"Requested context {window} is smaller than required {required} tokens")
    if window > positional_limit:
        raise ValueError(f"Requested context {window} exceeds positional/resource limit {positional_limit}")
    return window
