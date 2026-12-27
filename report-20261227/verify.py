"""Read-only audit. Python 3 and NumPy. Run from anywhere in extracted project."""
import csv,json,subprocess,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
for p in ['visual_compare/verify_archive.py','report-20261226/verify.py']:
    subprocess.run([sys.executable,str(root/p)],check=True)
R=root/'robustness_1227'
F=root/'feedback_1227'
def read(p):
    with p.open() as f:return list(csv.DictReader(f)) if p.suffix=='.csv' else list(map(json.loads,f))
def check(v,w):
    if not np.allclose(v,w,atol=.000001):raise ValueError((v,w))
def rank(x):
    _,i,n=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-n*.5)[i]
sds=[2701,2702,2703]
ds=read(F/'distance_trials.csv')
dt=read(F/'distance_summary.csv')
chosen=read(F/'chosen_trials.csv')
cs=read(F/'chosen_summary.csv')
for arm in ['random','fixed']:
    for seed in sds:
        a=np.load(F/f'orders_{arm}_{seed}.npy')
        assert a.shape==(25,288,4) and np.all(np.sort(a)==np.arange(4))
        assert len(np.unique(a.reshape(-1,4),axis=0))==(24 if arm=='random' else 1)
raw=read(root/'omnihand-vla/nnjepa_train.jsonl')
assert len(raw)==768 and sum(r['actual_mu']==None for r in raw)==263
assert sum(r['actual_mu']!=None and abs(r['mu']-r['actual_mu'])>1e-6 for r in raw)==329
a=np.load(root/'omnihand-vla/lib_library.npy').reshape(-1,21)
assert sum(np.abs(a[:,13:16]).max(1)>.1)==39
print('Historical friction, translation and permutation checks passed.')
for split in ['old','new']:
    scores=read(R/f'{split}.jsonl')
    assert len(scores)==288 and scores==read(F/f'{split}.jsonl')
    truths=np.array([r['passed'] for r in scores],int).reshape(72,4)
    assert all(len({tuple(r['a']) for r in scores[k:k+4]})==4 for k in range(0,288,4))
    assert truths.any(1).sum()==(54 if split=='old' else 45)
    base=read(R/f'closed_{split}.jsonl')
    for row in read(R/f'summary_{split}.csv'):
        g=[r for r in base if r['mode']==row['mode'] and r['train_seed']==int(row['seed'])]
        assert [r['ix'] for r in g]==list(range(72))
        check([sum(r['passed'] for r in g),sum(r['max_overlap_mm']>.5 for r in g)],[int(row['wins']),int(row['over'])])
        if row['mode']=='normal':ref=g
        assert all(a['rgb']==b['rgb'] and a['mass']==b['mass'] and a['mu']==b['mu'] for a,b in zip(ref,g))
        if row['mode']=='remap':assert all(a['slot']==b['slot'] for a,b in zip(ref,g))
    full=read(F/f'closed_{split}.jsonl')
    assert len(full)==432
    for i,(a,b) in enumerate(zip(full[::2],full[1::2])):
        assert a['mode']=='visual' and b['mode']=='feedback'
        assert a['ix']==i//3 and a['train_seed']==sds[i%3]
        assert all(a[k]==b[k] for k in ['train_seed','ix','shape','mass','mu','j','a','slot','order','rgb'])
        assert a['plans'][0]==b['plans'][0] and a['signals'][:2]==b['signals'][:2]
        if len(a['ms'])==1:assert a['reason']==b['reason']=='penetration limit'
    for row in read(F/'feedback_summary.csv'):
        if row['split']!=split:continue
        g=[r for r in full if r['mode']==row['mode'] and r['train_seed']==int(row['seed'])]
        assert len(g)==72
        check([sum(r['passed'] for r in g),sum(r['max_overlap_mm']>.5 for r in g)],[int(row['wins']),int(row['over'])])
    for row in dt:
        if row['split']!=split:continue
        samples=[r for r in ds if all(r[k]==row[k] for k in ['split','seed','arm','order'])]
        assert len(samples)==288
        d=np.array([float(r['distance']) for r in samples])
        y=np.array([int(r['passed']) for r in samples])
        assert np.array_equal(y,truths.ravel())
        check(np.corrcoef(rank(d),y)[0,1],float(row['spearman']))
        p=[]
        for x,g in zip(d.reshape(72,4),truths):
            if 0<sum(g)<4:p.append(np.mean([float(x[i]<x[j])+.5*(x[i]==x[j]) for i in range(4) for j in range(4) if g[i] and not g[j]]))
        check([len(p),np.mean(p)],[int(row['mixed']),float(row['paired_auc'])])
    for row in cs:
        if row['split']!=split:continue
        samples=[r for r in chosen if all(r[k]==row[k] for k in ['split','seed','mode'])]
        y=[r['passed'] for r in full if r['mode']==row['mode'] and r['train_seed']==int(row['seed'])]
        assert y==[int(r['passed']) for r in samples]
        check(np.corrcoef(rank([float(r['initial_distance']) for r in samples]),y)[0,1],float(row['spearman']))
    print(split,'paired trials, labels and latent rankings verified')
