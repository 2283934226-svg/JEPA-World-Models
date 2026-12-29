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
print(Counter(r['reason'] for r in rows),Counter(r['height_lost'] for r in rows))
db=[r for r in rows if r['state'] is not None and r['gate'] is not None]
print('eligible',len(db))
obj=np.array([r['obj'] for r in db]);objects=np.unique(obj)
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
binary=['stable','risk','ok','height_lost']
targets=['mass','mu','omega','speed80','omega80','slip']+binary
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
        for task in targets:
            y=np.array([r[task] for r in db],dtype=float);valid=np.isfinite(y)
            for lam in [.1,.01,1.]:
                yhat=np.full_like(y,np.nan);base=yhat.copy()
                kw=dict(module=module,kind=kind,seed=seed,target=task,lam=lam)
                scores=[]
                for o in objects:
                    tr=valid&(obj!=o);te=valid&(obj==o)
                    if not te.any():continue
                    yhat[te]=ridge(X,y,tr,te,lam);base[te]=y[tr].mean()
                    val=auc(y[te],yhat[te]) if task in binary else np.mean(abs(y[te]-yhat[te]))
                    scores.append(val)
                    if lam==.1:folds.append(dict(**kw,obj=o,n=int(te.sum()),score=val))
                if lam==.1:
                    for idx in np.flatnonzero(valid):preds.append(dict(**kw,id=db[idx]['id'],actual=y[idx],estimate=yhat[idx]))
                a,b=y[valid],yhat[valid]
                stats.append(dict(**kw,n=len(a),oos_R2=1-np.sum((a-b)**2)/np.sum((a-base[valid])**2) if task not in binary else '',mae=abs(a-b).mean() if task not in binary else '',baseline_mae=abs(a-base[valid]).mean() if task not in binary else '',auc=auc(a,b) if task in binary else '',fold_macro=np.nanmean(scores),fold_count=int(np.isfinite(scores).sum())))
save('metrics.csv',stats);save('folds.csv',folds);save('oof.csv',preds)
save('labels.csv',[{k:v for k,v in r.items() if k not in ('state','gate')} for r in rows])
(root/'weights.json').write_text(json.dumps(hashes,indent=1))
for m in ('gate','multi'):
 for task in targets:
    print(m,task,end=' ')
    for kind in ['JEPA','MLP','random','raw']:
        q=[s for s in stats if s['module']==m and s['target']==task and s['kind']==kind and s['lam']==.1]
        print('%.3f/%.3f'%(np.mean([s['auc' if task in binary else 'mae'] for s in q]),np.mean([s['fold_macro' if task in binary else 'oos_R2'] for s in q])),end=' ')
    print(q[0]['n'],q[0]['fold_count'])
