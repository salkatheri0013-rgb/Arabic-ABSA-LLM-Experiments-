"""Static, non-executing checks for this cleaned GitHub release."""
import json, pathlib, re, sys
root=pathlib.Path(__file__).resolve().parent
nbp=root/'arabic_absa_experiment_code_only.ipynb'
nb=json.loads(nbp.read_text(encoding='utf-8'))
assert nb.get('cells'), 'Notebook has no cells'
for i,c in enumerate(nb['cells']):
    assert not c.get('outputs'), f'Cell {i} contains saved outputs'
    assert c.get('execution_count') is None, f'Cell {i} has execution count'
    assert not c.get('attachments'), f'Cell {i} has attachments'
source='\n'.join(''.join(c.get('source',[])) for c in nb['cells'])
for label,pattern in [
    ('absolute local Windows path',r'[A-Za-z]:\\(?:Users|Documents)'),
    ('apparent OpenAI API key',r'sk-(?:proj-)?[A-Za-z0-9_-]{10,}'),
    ('OpenAI Batch job identifier',r'\bbatch_[A-Za-z0-9]{16,}\b'),
    ('OpenAI file identifier',r'\bfile-[A-Za-z0-9]{16,}\b'),
    ('original private candidate filename',r'200_samples_Somayah_agreement'),
    ('original private annotation filename',r'annotated_400_by'),
    ('historical smoke-test review string',r'الموظفون متعاونون، والغرفة نظيفة'),
    ('old embedding example 1',r'query: الفندق ممتاز والخدمة رائعة'),
    ('old embedding example 2',r'query: الغرفة غير مريحة والموقع بعيد'),
    ('old prompt smoke-test review',r'الموظفون متعاونون والغرفة نظيفة'),
]:
    if re.search(pattern,source):
        raise RuntimeError(f'Potential private information: {label}')
for file in root.rglob('*'):
    if file.is_file() and file.suffix.lower() in {'.xlsx','.xls','.csv','.jsonl','.parquet','.pkl','.npz','.npy'}:
        raise RuntimeError(f'Data file present: {file.relative_to(root)}')
print(f'PASS: {len(nb["cells"])} output-free cells; no scanned private paths, identifiers or data files.')
print('WARNING: Static checks cannot prove all data is safe; inspect code before public upload.')
