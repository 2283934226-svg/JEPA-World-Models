"""Read-only cross-check of report findings with Python 3 standard library."""
import csv, json, collections
from pathlib import Path
root=Path(__file__).resolve().parent
def read(file):
    with (root/file).open() as f:
        return list(csv.DictReader(f)) if file.endswith('.csv') else list(map(json.loads,f))
x=read('test.jsonl')
raw=read('audit4.jsonl')
audit=read('audit4.csv')
groups={r['method']:x[i::8] for i,r in enumerate(x[:8])}
assert len(groups)==8 and len(x)==576 and len(raw)==288 and len(audit)==72
assert len(read('train.jsonl'))==len(read('on_policy.jsonl'))==288
def key(r):return (r['obj'],r['case'],r['mass'],r['mu'],*r['rgb'])
assert len({key(r) for r in x})==72
assert all(key(r)==key(x[i//8*8]) for i,r in enumerate(x))
full=groups['Fast-JEPA']
assert sum(r['j']==0 for r in full)==67
assert sum(len(r['ms'])==1 and r['reason']=='penetration limit' for r in full)==31
for s in read('summary.csv'):
    g=groups[s['method']]
    assert all(r['method']==s['method'] for r in g)
    assert sum(r['passed'] for r in g)==int(s['wins'])
    assert sum(r['max_overlap_mm']>.5 for r in g)==int(s['over'])
    print(s['method'],s['wins'],s['over'])
for row in read('contrasts.csv'):
    g=groups[row['reference']]
    assert sum(a['passed'] and not b['passed'] for a,b in zip(full,g))==int(row['full_only'])
    assert sum(b['passed'] and not a['passed'] for a,b in zip(full,g))==int(row['reference_only'])
for i,r in enumerate(audit):
    chunk=raw[4*i:4*i+4]
    assert len({tuple(a['a']) for a in chunk})==4
    assert all(key(a)==key(full[i]) and a['j']==j for j,a in enumerate(chunk))
    assert r['mask']==''.join(str(int(a['passed'])) for a in chunk)
    assert int(r['coverage'])==int('1' in r['mask'])
    for model in ['JEPA','MLP']:assert r['mask'][int(r[model])]==r[model+'_pass']
    assert int(r['JEPA'])==groups['JEPA-4'][i]['j']
assert [sum(int(r[k]) for r in audit) for k in ['coverage','JEPA_pass','MLP_pass']]==[54,17,47]
assert all(r in [dict(a,caption=r['caption']) for a in x] for r in read('highlights.jsonl'))
print('Paired trials, contrasts, coverage and video selection OK')
