"""Separate diagnostic capture from measured, verified token generation."""
import logging
import re
from pathlib import Path


def warm_decode_index(timings, count):
    seen=set()
    for i,sample in enumerate(timings[:count]):
        if i==0:
            continue
        variant=tuple(sample['variant'])
        if variant in seen:
            return i
        seen.add(variant)
    return None


class TraceLoss(logging.Handler):
    def __init__(self):
        super().__init__()
        self.events=0
        self.warnings=0

    def emit(self, record):
        match=re.search(r'torch_tpu tracing dropped (\d+) events',record.getMessage())
        if match:
            self.events+=int(match.group(1))
            self.warnings+=1


def capture_verified_decode(make_session, prompt, generated, timings, directory, sync, select_token, target="tpu"):
    """Replay only as far as a representative warm decode, without touching generation state."""
    index=warm_decode_index(timings,len(generated))
    if index is None:
        return {'status':'no_warm_variant'}
    import torch
    if target not in ("tpu","cuda"):
        raise ValueError("Unsupported accelerator profiler")
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    session=make_session(len(prompt)+len(generated))
    handler=TraceLoss()
    logger=logging.getLogger('absl')
    try:
        for i in range(index):
            logits=session.run(prompt if i==0 else [generated[i-1]],check_finite=False)
            if select_token(logits)[0]!=generated[i]:
                raise RuntimeError('Profile replay diverged from qualified trajectory')
        sync()
        logger.addHandler(handler)
        if target=="tpu":
            from torch.tpu.profiler import TpuProfilerConfig
            config=TpuProfilerConfig(host_tracer_level=1,device_tracer_level=1,python_tracer_level=0,run_dir=directory)
            options=dict(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.TPU],experimental_config=config,on_trace_ready=torch.profiler.tensorboard_trace_handler(str(directory)))
        else:
            options=dict(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True)
        with torch.profiler.profile(**options) as prof:
            logits=session.run([generated[index-1]],check_finite=False)
            chosen,_=select_token(logits)
            sync()
            prof.step()
        if chosen!=generated[index]:
            raise RuntimeError('Profiled token diverged from qualified trajectory')
        if target=="cuda": prof.export_chrome_trace(str(directory/"decode.json"))
        files=sum(1 for f in directory.rglob('*') if f.is_file())
        return {'target':target,'status':'captured_review_required' if files and not handler.warnings else 'incomplete','files':files,'observed_dropped_events':handler.events,'observed_warnings':handler.warnings,'trace_completeness':'incomplete' if handler.warnings else 'not_established','step':index}
    finally:
        logger.removeHandler(handler)
        session.close()
