"""Read-only reconstruction of the primary statistics from raw final positions.
The action-switch breakdown is exploratory, added after primary scoring."""
import csv,json
from pathlib import Path
import numpy as np
from lock import validate
from predict import sha

n=validate()
raw=np.load('test/raw.npz')
pos=raw['pos'].reshape(n,2,2,-1)
f=raw['force'][:,280::160]
assert np.array_equal(f,np.load('test/obs.npz')['f'])
assert raw['errors'].max()<1e-7
gap=np.abs(pos[:,:,0,439::160]-pos[:,:,1,439::160])
assert gap.shape==(n,2,10)
best=gap.max(-1)
r=best[:,:,None]-gap
floor=r.mean(1).min(1)
conflict=~(r<=1e-8).all(axis=1).any(axis=-1)
assert conflict.sum()==json.load(open('test/result.json'))['conflicts']
files=json.load(open('test/pred/manifest.json'))
cases=np.load('test/cases.npz')
scores=list(csv.DictReader(open('test/scores.csv')))
effects={q['effect']:q for q in csv.DictReader(open('test/effects.csv'))}
groups={};summary=[];diag=[]
for key,digest in files.items():
    p=Path('test/pred')/(key+'.npy')
    assert sha(p)==digest
    pred=np.load(p).astype(float)
    sep=abs(pred[...,0]-pred[...,1])
    force=np.where(sep==sep.max(-1,keepdims=True),f[:,None,None,None,:],np.inf).min(-1)
    choice=(force[...,None]==f[:,None,None,None,:]).argmax(-1)
    assert np.array_equal(choice,cases[key+'_candidate'])
    reg=np.take_along_axis(r[:,:,None,None,:],choice[...,None],-1)[...,0]
    np.testing.assert_allclose(reg,cases[key+'_regret'],atol=1e-6)
    assert np.all(reg.mean((1,2))[:,2:]>=floor[:,None]-1e-10)
    groups.setdefault(key.split('_')[0],[]).append((choice,reg))
for m in [*groups,'5N','farthest']:
    rows=[q for q in scores if q['model']==m]
    row=dict(model=m)
    for c in 'HPMN':
        sels=[q for q in rows if q['condition']==c]
        row[c]=np.mean([float(q['regret']) for q in sels])
        row[c+'_optimal']=np.mean([float(q['optimal']) for q in sels])
    effect=effects[m+' H-P']
    row.update(gain=float(effect['mean']),low=effect['low'],high=effect['high'])
    summary.append(row)
    if m not in groups:
        continue
    jj,ll=[np.stack(a) for a in zip(*groups[m])]
    d=ll[...,0]-ll[...,1]
    np.testing.assert_allclose(d.mean(),row['gain'],atol=1e-12)
    assert abs(row['H']-row['P']-d.mean())<1e-12
    if m=='GRU-JEPA':
        # Equivalent nonparametric bootstrap with an independent stream, only a numerical check.
        paired=d.mean((0,2,3))
        rng=np.random.default_rng(92217)
        check=np.percentile(np.concatenate([paired[rng.integers(n,size=(100,n))].mean(1) for i in range(100)]),[2.5,97.5])
        np.testing.assert_allclose(check,[float(effect['low']),float(effect['high'])],atol=.002)
        print('check interval',check)
    for label,index in [('all',np.ones(n,bool)),('conflict',conflict),('shared',~conflict)]:
        dx=d[:,index]
        diag.append(dict(model=m,subset=label,groups=int(index.sum()),
                       switch=np.mean(jj[:,index,...,0]!=jj[:,index,...,1]),
                       improve=np.mean(dx>1e-8),worse=np.mean(dx< -1e-8),gain=dx.mean(),
                       P_twins_different=np.mean(jj[:,index,0,:,1]!=jj[:,index,1,:,1])))
for filename,rows in [('summary.csv',summary),('exploratory.csv',diag)]:
    with open(filename,'w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
print(len(files),'saved predictions verified, common-history floor',floor.mean())
