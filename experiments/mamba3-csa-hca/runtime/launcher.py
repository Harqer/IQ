"""Execute the source-controlled durable IQ stages in a single inference process."""
from pathlib import Path
import hashlib
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
STAGE_DIR=Path(__file__).resolve().parent/'stages'
STAGE_NAMES=('01_setup','02_auth','03_source','04_checkpoint','05_model','06_cache','07_dispatch','08_validation','09_generation','10_diagnostics')


def clean_revision(root):
    head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=all'],text=True).strip():
        raise RuntimeError('IQ source checkout is not clean')
    return head


class IQRun:
    def __init__(self,settings):
        if any(k=='iq_runtime' or k.startswith('iq_runtime.') for k in sys.modules):
            from iq_runtime import config
            if Path(config.__file__).resolve().parent!=ROOT/'iq_runtime':
                raise RuntimeError('A different IQ runtime is already imported')
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(ROOT))
        from iq_runtime.config import Settings
        if not isinstance(settings,Settings): raise TypeError('Expected repository Settings')
        self.revision=clean_revision(ROOT)
        modules={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'iq_runtime').glob('*.py'))}
        stage_sources={name:(STAGE_DIR/(name+'.py')).read_bytes() for name in STAGE_NAMES}
        h=hashlib.sha256(Path(__file__).read_bytes())
        for name,source in stage_sources.items():
            h.update(name.encode()+b'\0');h.update(hashlib.sha256(source).digest())
        self.namespace={'__name__':'__main__','SETTINGS':settings,'SOURCE_REPO':ROOT,'REV':self.revision,'MODULE_HASHES':modules,'NOTEBOOK_EXECUTION_HASH':h.hexdigest()}
        self._code={name:compile(source,str(STAGE_DIR/(name+'.py')),'exec') for name,source in stage_sources.items()}

    def run_stage(self,name):
        if clean_revision(ROOT)!=self.revision: raise RuntimeError('IQ revision changed during run')
        exec(self._code[name],self.namespace)

    def initialize(self):
        for name in STAGE_NAMES[:7]:
            self.run_stage(name)

    def qualify(self):
        self.run_stage('08_validation')

    def generate(self):
        self.run_stage('09_generation')


def main(argv=None):
    """Read-only inference by default; backend is initialized only in this process."""
    import argparse
    parser=argparse.ArgumentParser(description="IQ checkpoint-compatible inference")
    parser.add_argument('--checkpoint-schema',type=int,choices=(10,11),default=11)
    parser.add_argument('--backend',choices=('auto','tpu','cuda'),default='auto')
    parser.add_argument('--persist-inference',action='store_true')
    parser.add_argument('--resume-inference',action='store_true')
    parser.add_argument('--persist-compiler-cache',action='store_true')
    parser.add_argument('--profile-accelerator',action='store_true')
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--max-new-tokens',type=int,default=32)
    parser.add_argument('--context-window',type=int,default=None,help='Qualify this many total tokens; defaults to the trained baseline or request length, whichever is larger')
    parser.add_argument('--qualify-only',action='store_true',help='Run real startup and numerical qualification; do not enter generation or publish durable state')
    parser.add_argument('--readiness',action='store_true',help='Run one qualified model and four real smoke prompts without repeated setup')
    args=parser.parse_args(argv)
    if args.readiness and (args.qualify_only or args.persist_inference or args.resume_inference or args.persist_compiler_cache):
        parser.error('--readiness is a read-only, fresh full qualification and bulk generation')
    if args.readiness and args.prompt != parser.get_default('prompt'):
        parser.error('--readiness uses fixed evaluation prompts, not --prompt')
    if args.qualify_only and (args.persist_inference or args.resume_inference or args.persist_compiler_cache):
        parser.error('--qualify-only is read-only; durable persistence/resume is not permitted')
    if 'torch' in sys.modules or 'torch_tpu' in sys.modules:
        raise RuntimeError('Launch this script in a fresh Python process before importing Torch')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(ROOT))
    from iq_runtime.config import Settings
    if args.readiness:
        from iq_runtime.readiness import CASES, run_bulk
        args.prompt=CASES[0].prompt
    run=IQRun(Settings(mode='inference',backend=args.backend,allow_cpu_int8=False,
                       inference_checkpoint_schema=args.checkpoint_schema,
                       persist_inference=args.persist_inference,resume_inference=args.resume_inference,
                       persist_compiler_cache=args.persist_compiler_cache,profile_accelerator=args.profile_accelerator,
                       prompt=args.prompt,max_new_tokens=args.max_new_tokens,
                        inference_context_window=args.context_window))
    print('SOURCE VERIFIED:',run.revision,flush=True)
    run.initialize()
    run.qualify()
    if args.qualify_only:
        print('NUMERICAL QUALIFICATION PASSED; generation not run; production_certified=false',flush=True)
        return
    run.generate()
    if args.readiness:
        with run.namespace['stage']('bulk_readiness'):
            run_bulk(run.namespace)


if __name__=='__main__':
    main()
