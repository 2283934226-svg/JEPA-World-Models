import sys,json,hashlib,csv
from pathlib import Path
import torch as t,numpy as np
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent
src=root.parent/'lift_gate'
sys.path.insert(0,str(src))
from decision import Decision
from goals import Goals
seeds=[2701,2702,2703]
rows=[json.loads(l) for f in sorted(root.glob('obj*.jsonl')) for l in f.open()]
assert len(rows)==len(set(r['id'] for r in rows))==576
groups=Counter((r['obj'],r['pose'],r['rep']) for r in rows)
assert len(groups)==64 and set(groups.values())=={9}
def save(name,lines):
 with (root/name).open('w') as f:
    w=csv.DictWriter(f,list(lines[0]));w.writeheader();w.writerows(lines)
def auc(y,x):
 if len(np.unique(y))!=2:return np.nan
 d=x[y==1,None]-x[None,y==0]
 return (np.sum(d>0)+.5*np.sum(d==0))/d.size
def ridge(X,y,tr,te,lam):
 m=X[tr].mean(0);sd=X[tr].std(0);sd[sd<1e-6]=1
 Z=(X-m)/sd;a=Z[tr];b=y[tr].mean()
 return Z[te]@np.linalg.solve(a.T@a+lam*tr.sum()*np.eye(a.shape[1]),a.T@(y[tr]-b))+b
t.set_grad_enabled(False)
stats=[];folds=[];preds=[];hashes={}

old={r['id']:r for f in (root.parent/'linear_probe').glob('obj*.jsonl') for r in map(json.loads,f.open())}
for r in rows:
 v=old[r['id']]
 assert all(r[k]==v[k] for k in ['obj','mass','mu','reason','gate','ok','peak','stable'])
 assert r['states'][0]==v['state']
 if r['windows'] and v['speed80']!=None:assert abs(r['windows'][0]['drift']/.08-v['speed80'])<1e-6
print('verified',len(rows))
def data(h):
 for r in rows:
    w=r['windows']
    if len(r['states'])<=h or len(w)<h:continue
    a=w[h-1] if h else {}; b=w[h] if len(w)>h else {}
    yield dict(id=r['id'],obj=r['obj'],mass=r['mass'],mu=r['mu'],state=r['states'][h],gate=a.get('gate',r['gate']),past=a.get('tangent'),next=b.get('tangent'),drift=b.get('drift'),air=a.get('air',0)==80,common=len(w)>=19 and all(v['air']==80 and v['touch']>=13 for v in w[8:19]))
targets=['mass','mu','past','next','drift']
def features(db):
 for module,cls,key in [('gate',Decision,'gate'),('multi',Goals,'state')]:
  x=t.tensor([r[key] for r in db],dtype=t.float32)
  prev=None
  for seed in seeds:
     for kind in ['JEPA','MLP','random','raw']:
         t.manual_seed(seed);net=cls()
         if kind in ['JEPA','MLP']:
             file=src/f'{module}_{kind}_{seed}.pt'
             hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
             net.load_state_dict(t.load(file,weights_only=True))
             if prev is None:prev=(net.mu.clone(),net.sd.clone())
             assert t.equal(net.mu,prev[0]) and t.equal(net.sd,prev[1])
         else:net.mu.copy_(prev[0]);net.sd.copy_(prev[1])
         net.eval().requires_grad_(False)
         n,cap=(26,4) if key=='gate' else (28,5)
         X=(net.encode(x) if kind!='raw' else ((x[:,:n]-net.mu[:n])/net.sd[:n]).clamp(-cap,cap)).numpy().astype(float)
         assert np.isfinite(X).all()
         yield module,seed,kind,X
for h in range(19):
 db=list(data(h));obj=np.array([r['obj'] for r in db]);objects=np.unique(obj)
 assert len(objects)==8
 print(h*80,len(db),sum(r['air'] for r in db),sum(r['common'] for r in db))
 for mod,seed,kind,X in features(db):
    for task in targets:
        if not h and task=='past':continue
        y=np.array([r[task] for r in db],float)
        for cohort in ['available','common']:
            keep=np.isfinite(y)
            if cohort=='common':keep &= np.array([r['common'] for r in db])
            kw=dict(module=mod,seed=seed,kind=kind,ms=h*80,target=task,cohort=cohort)
            yh=np.full_like(y,np.nan);base=yh.copy()
            for o in objects:
                tr=keep&(obj!=o);te=keep&(obj==o)
                if not te.any():continue
                yh[te]=ridge(X,y,tr,te,.1);base[te]=y[tr].mean()
                folds.append(dict(**kw,obj=o,n=int(te.sum()),mae=abs(y[te]-yh[te]).mean(),sse=np.sum((y[te]-yh[te])**2),null_sse=np.sum((y[te]-base[te])**2)))
            err=y[keep]-yh[keep];null=y[keep]-base[keep]
            assert np.isfinite(err).all()
            stats.append(dict(**kw,n=int(keep.sum()),mae=abs(err).mean(),base_mae=abs(null).mean(),r2=1-err@err/(null@null)))
            if cohort=='available' and h in [0,1,2,4,6,8,12,16,18]:
                for j in np.where(keep)[0]:preds.append(dict(**kw,id=db[j]['id'],y=y[j],prediction=yh[j]))
assert hashes==json.load(open(root.parent/'linear_probe'/'weights.json'))
save('metrics.csv',stats);save('folds.csv',folds);save('predictions.csv',preds)
