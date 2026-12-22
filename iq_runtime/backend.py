"""Hardware selection before installing backend-specific packages. No mid-run fallback."""
import os, shutil, subprocess, contextlib
from pathlib import Path
from .config import TPU_ALLOW_EXCESS_PRECISION

def hardware_signals():
    tpu=bool(os.environ.get('COLAB_TPU_ADDR') or os.environ.get('TPU_ACCELERATOR_TYPE') or os.environ.get('TPU_NAME') or list(Path('/dev').glob('accel*')) or list(Path('/dev/vfio').glob('[0-9]*')))
    gpu=bool(shutil.which('nvidia-smi') and subprocess.run(['nvidia-smi','-L'],capture_output=True).returncode==0)
    return tpu,gpu

def backend_candidates(settings, tpu, gpu):
    available={'tpu':tpu,'cuda':gpu,'cpu_int8':settings.mode=='inference' and settings.allow_cpu_int8}
    order=('tpu','cuda','cpu_int8') if settings.backend=='auto' else (settings.backend,)
    candidates=[x for x in order if available[x]]
    if not candidates: raise RuntimeError('No requested usable backend attached. '+('CPU training is forbidden; ' if settings.mode=='train' else '')+'Change Colab runtime type.')
    return candidates

def choose_backend(settings,tpu,gpu):
    return backend_candidates(settings,tpu,gpu)[0]

def select_backend(settings,tpu,gpu,probe,on_failure=lambda target,err:None):
    """Probe candidates in isolated subprocesses; never fall back after model execution."""
    last_error=None
    for target in backend_candidates(settings,tpu,gpu):
        try: probe(target)
        except Exception as exc:
            on_failure(target,exc)
            if settings.backend!='auto': raise
            last_error=exc
        else: return target
    raise RuntimeError('All requested attached backend probes failed') from last_error

def precision_scope(device, level="HIGHEST"):
    """Set MXU precision at the execution boundary, outside compiled graphs."""
    if device.type=='tpu':
        import torch
        return torch.tpu.precision(getattr(torch.tpu.Precision, level))
    return contextlib.nullcontext()

def eager_scope(device, enabled=True):
    """Select an explicit TPU eager policy; never alter CUDA/CPU execution."""
    if device.type=='tpu':
        import torch
        mode=torch.tpu.EagerMode.DEFER_AND_FUSE if enabled else torch.tpu.EagerMode.DEFER_NEVER
        return torch.tpu.set_eager_mode(mode)
    return contextlib.nullcontext()

def compile_inference_graph(fn, backend):
    """Compile native TPU graphs; no mandatory Triton codegen on SM75."""
    import torch
    return torch.compile(fn,backend=backend,fullgraph=True,dynamic=False)


def precision_probe(device, backend="tpu", compute_dtype=None):
    """Verify actual eager and compiled FP32 precision and native low-precision rounding.

    Binary fractions give exact CPU expectations; diagonal matrices exercise
    MXU contraction without cancellation. No model weights or random inputs.
    Run before model compilation with the immutable precision configuration.
    """
    import torch
    dtype=compute_dtype if compute_dtype is not None else torch.bfloat16
    eye=torch.eye(128,dtype=torch.float32,device="cpu")
    a=eye*(1+2**-12); b=eye*(1+2**-10)
    expected_fp32=(a.double()@b.double()).float()
    c=(eye*(1+2**-6)).to(dtype); d=(eye*(1+2**-7)).to(dtype)
    expected_round=(c.float()@d.float()).to(dtype).float()
    def compute(a,b,c,d,scale):
        return a@b, (c@d)*scale
    paths=[("eager",compute)]
    if backend is not None: paths.append(("compiled",compile_inference_graph(compute,backend)))
    inputs=tuple(x.to(device) for x in (a,b,c,d,torch.ones(1,dtype=torch.float32)))
    with torch.inference_mode(), precision_scope(device), torch.autocast(device_type=device.type,enabled=False):
        for label,fn in paths:
            high,rounded=fn(*inputs)
            if high.dtype!=torch.float32 or rounded.dtype!=torch.float32:
                raise RuntimeError(label+" precision probe returned unexpected dtype")
            torch.testing.assert_close(high.cpu(),expected_fp32,atol=1e-7,rtol=0,msg=label+" FP32 contraction precision contract failed")
            torch.testing.assert_close(rounded.cpu(),expected_round,atol=0,rtol=0,msg=label+" "+str(dtype)+" intermediate rounding contract failed")
    return {"fp32":"HIGHEST","intermediate_dtype":str(dtype),"intermediate_rounding":"preserved","eager_verified":True,"eager_and_compiled":backend is not None}


def initialize(target):
    import torch
    import importlib.metadata as im
    class Accelerator:
        def __init__(self):
            self.target=target
            if target=='tpu':
                import torch_tpu  # register backend before probing
                torch.tpu.allow_excess_precision=TPU_ALLOW_EXCESS_PRECISION
                if torch.tpu.allow_excess_precision!=TPU_ALLOW_EXCESS_PRECISION: raise RuntimeError("TPU excess precision policy rejected")
                if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type!='tpu': raise RuntimeError('TorchTPU initialization failed; no silent fallback')
                if torch.accelerator.device_count()!=1: raise RuntimeError('Select a single-chip TPU v5e-1')
                self.device=torch.device('tpu',torch.accelerator.current_device_index()); self.dtype=torch.bfloat16
                self.name=torch.tpu.get_device_properties().name; self.mem=torch.accelerator
                name=self.name.lower().replace(' ','').replace('-','')
                if 'v5e' not in name and 'v5lite' not in name: raise RuntimeError('Expected v5e-1, detected '+self.name)
            elif target=='cuda':
                if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
                if torch.cuda.device_count()!=1: raise RuntimeError('Only a single accelerator is qualified by design')
                self.device=torch.device('cuda:0'); self.dtype=torch.float16
                self.name=torch.cuda.get_device_name(self.device); self.mem=torch.cuda
                if 'T4' not in self.name or torch.cuda.get_device_capability(self.device)!=(7,5): raise RuntimeError('This CUDA profile targets the T4 only')
            else:
                self.device=torch.device('cpu'); self.dtype=torch.float32; self.name='CPU INT8 inference'; self.mem=None
            torch.set_float32_matmul_precision('highest')
            if target=='cuda':
                # Turing uses native FP16 Tensor Cores. Keep FP32 accumulation;
                # do not authorize optional reduced-precision partial sums.
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        def sync(self):
            if self.mem:self.mem.synchronize()
        def info(self):
            self.sync()
            if target=='tpu':return self.mem.get_memory_info()
            if target=='cuda':return self.mem.mem_get_info(self.device)
            import psutil
            m=psutil.virtual_memory(); return m.available,m.total
        def _metric(self,name):
            self.sync(); return getattr(self.mem,name)() if self.mem else None
        def allocated(self):return self._metric('memory_allocated')
        def reserved(self):return self._metric('memory_reserved')
        def peak(self):return self._metric('max_memory_allocated')
        def peak_reserved(self):return self._metric('max_memory_reserved')
        def reset_peak(self):
            self.sync()
            if self.mem:self.mem.reset_peak_memory_stats()
        def identity(self):
            v={'device':str(self.device),'name':self.name,'torch':str(torch.__version__),'precision':torch.get_float32_matmul_precision(),'dtype':str(self.dtype)}
            if target=='tpu':v.update({k:im.version(k) for k in ('torch_tpu','libtpu')},mxu_reference_precision='HIGHEST',allow_excess_precision=torch.tpu.allow_excess_precision)
            elif target=='cuda':v.update(cuda=torch.version.cuda,capability=torch.cuda.get_device_capability(self.device),tf32=torch.backends.cuda.matmul.allow_tf32,fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,blas_backend=str(torch.backends.cuda.preferred_blas_library()))
            return v
    return Accelerator()
