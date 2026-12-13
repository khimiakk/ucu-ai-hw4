"""Build the private E15 transfer archive from completed E10/E14 artifacts.

Adapted from the executed HW4_14_Export_To_Kaggle notebook.
This utility does not generate predictions or train models. Never commit its output.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

KEY = 'be3b223ea6451781'

def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def collect_inputs(root):
    e14 = root / 'private/E14_verified_tool_distillation'
    adapter = e14 / 'training' / KEY / 'adapter'
    marker = json.loads((adapter/'complete.json').read_text())
    assert marker['step'] == 71
    assert marker['files']['adapter_model.safetensors'] == '82a50d388cf6375c916b516193a5e4140b23a7796eda4c8f548f0dd94946d286'
    assert set(marker['files']) == {'adapter_config.json','adapter_model.safetensors'}
    for name,digest in marker['files'].items():
        assert file_sha(adapter/name)==digest, f'Adapter hash mismatch: {name}'
    trace_hash=marker['identity']['trace_sha256']
    trace=e14/f'training_traces_{trace_hash[:16]}.json'
    traces=json.loads(trace.read_text())
    assert len(traces)==1132 and fingerprint(traces)==trace_hash
    files=[adapter/'complete.json', adapter/'adapter_config.json', adapter/'adapter_model.safetensors',
           trace, e14/'training'/KEY/'validation_candidates.csv',
           root/'submissions'/f'S05_direct_tool_{KEY}.csv']
    for name,n in [('E10A_finetuned_retrieval',306),('S03_gemma_qlora_retrieval',3561)]:
        path=root/'private/E10_advanced_inference'/f'{name}_checkpoint.json'
        obj=json.loads(path.read_text())
        assert obj['run_config']['experiment_id']==name and len(obj['records'])==n, name
        files.append(path)
    for name,n in [('student_tool_validation',306),('student_tool_test',3561)]:
        found=0
        for manifest in sorted((e14/'generations'/name).glob('*/manifest.json')):
            sem=json.loads(manifest.read_text())
            if sem.get('name')!=name or sem.get('samples')!=n or sem.get('batch_size')!=4 or sem.get('identity',{}).get('adapter_sha256')!=marker['files']['adapter_model.safetensors']:
                continue
            batch_files=[]
            for start in range(0,n,4):
                valid=[]
                for suffix in ('.json','.backup.json'):
                    path=manifest.parent/f'{start:05d}{suffix}'
                    try:
                        obj=json.loads(path.read_text()); rows=obj['records']
                        if obj['semantic']==sem and obj['sha256']==fingerprint(rows) and len(rows)==min(4,n-start): valid.append((path,rows))
                    except (OSError,ValueError,KeyError,TypeError): pass
                if not valid or any(r!=valid[0][1] for _,r in valid): break
                batch_files.append(valid[0][0]) # one verified copy per batch is enough for migration
            else:
                files.extend([manifest,*batch_files]); found+=1
        assert found, f'No complete checkpoint found for {name}'
        print(name,':',found,'complete run(s)')
    missing=[str(p) for p in files if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    return sorted(set(files))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='Completed UCU_AI_HW4 artifact directory')
    parser.add_argument('--output', type=Path, help='Output ZIP (default: <root>/E15_kaggle_inputs.zip)')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else root / 'E15_kaggle_inputs.zip'
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output.exists():
        raise FileExistsError(f'Preserve the existing archive: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    files = collect_inputs(root)
    manifest = {'format': 'E15_kaggle_inputs_v1', 'files': {str(p.relative_to(root)): file_sha(p) for p in files}}
    tmp = output.with_name(output.name + '.tmp')
    try:
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=3) as z:
            for p in files:
                z.write(p, str(p.relative_to(root)))
            z.writestr('transfer_manifest.json', json.dumps(manifest, sort_keys=True))
        with ZipFile(tmp) as z:
            assert z.testzip() is None
            assert set(z.namelist()) == set(manifest['files']) | {'transfer_manifest.json'}
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print('Files selected:', len(files))
    print('Transfer archive:', output)
    print('SHA-256:', file_sha(output))
    print('Export integrity: PASS')


if __name__ == '__main__':
    main()
