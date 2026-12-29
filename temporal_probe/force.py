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

res=[]
for h in range(19):
 db=list(data(h));obj=np.array([r['obj'] for r in db])
 X=np.array([r['state'][:28] for r in db])
 y=np.array([r['mass'] for r in db])
 for scope in ['available','common']:
    use=np.array([r['common'] or scope=='available' for r in db])
    def mae(x):
        pred=np.zeros_like(y,dtype=float)
        for o in np.unique(obj):
            tr=use&(obj!=o);te=use&(obj==o)
            pred[te]=ridge(x,y,tr,te,.1)
        return np.mean(abs(pred[use]-y[use]))
    res.append(dict(scope=scope,ms=80*h,n=sum(use),force_only=mae(X[:,12:13]),without_force=mae(np.delete(X,12,1)),all_features=mae(X)))
save('force.csv',res)
