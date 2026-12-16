from google.colab import files
import zipfile
# Export failure diagnostics even after a settings edit, but do not export stale success.
if SETTINGS!=RUN_SETTINGS:
    try: require_settings()
    except RuntimeError: pass
bundle=WORK/('iq-qualification-'+RUN_ID+'.zip')
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    state=json.loads((WORK/'qualification.json').read_text())
    for name in ('training-result.json','runtime-source-hashes.json','qualification.json','trace.jsonl','setup.log','fault.log','result.json','parity.json','benchmark.json','layer-trace.jsonl','environment-lock.txt','pip-check.txt','tpu-install-report.json','inference-install-report.json','model-artifacts.json'):
        q=WORK/name
        if name=='training-result.json' and state['state']!='training_checkpoint_verified': continue
        if name in ('result.json','benchmark.json') and state['state'] not in ('workload_passed_review_required','qualification_incomplete_or_threshold_failed','cpu_fallback_unqualified'): continue
        if name=='parity.json' and state['state'] not in ('numerical_gate_passed','workload_passed_review_required','qualification_incomplete_or_threshold_failed'): continue
        if q.exists(): z.write(q,arcname=name)
    if state['state']!='failed':
        for q in WORK.glob('phase-*.json'): z.write(q,arcname=q.name)
    for folder in ('xprof','cuda-profile','compiler-trace'):
        for q in (WORK/folder).rglob('*'):
            if q.is_file() and not q.is_symlink(): z.write(q,arcname=str(q.relative_to(WORK)))
if globals().get('DURABLE') is not None:
    if callable(globals().get('persist_compiler')): persist_compiler('diagnostics_export')
    if callable(globals().get('persist_evidence')): persist_evidence('diagnostics_export',profiles=True)
files.download(str(bundle))
