import sys,csv,json,numpy as np,torch as t
from pathlib import Path
sys.path.insert(0,'../lift_gate')
from decision import Decision
t.set_grad_enabled(False)
def save(path,rows):
 with open(path+'.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
cases=[json.load(open(f'case{i:03}.json')) for i in range(144)]
assert all(c['id']==i for i,c in enumerate(cases))
X=t.tensor([c['rows'][0]['steps'][0] for c in cases])
probe=[r for f in sorted(Path('../linear_probe').glob('obj*.jsonl')) for r in map(json.loads,f.open())]
assert len(probe)==576
P=t.tensor([r['gate'] for r in probe])
obj=np.array([r['obj'] for r in probe])
def decode(z):
 z=z.numpy().astype(float)
 y=np.array([[r[k] for k in ('mass','mu','omega')] for r in probe]);pred=np.zeros_like(y)
 for o in np.unique(obj):
    tr=obj!=o;te=~tr
    a=(z-z[tr].mean(0))/np.maximum(z[tr].std(0),1e-6);b=y[tr].mean(0)
    pred[te]=a[te]@np.linalg.solve(a[tr].T@a[tr]+.1*tr.sum()*np.eye(z.shape[1]),a[tr].T@(y[tr]-b))+b
 return dict(zip(['mass_g','friction','omega'],abs(y-pred).mean(0)))
def score(rows):
 air=[r for r in rows if r['air_ms']>0]
 return dict(wins=sum(r['ok'] for r in rows),hold=sum(r['stable'] for r in rows),risk=sum(r['risk'] for r in rows),air=len(air),slip_median=np.median([r['slip'] for r in air]),slip_over6=sum(r['slip']>6 for r in air),now=sum(r['action']==0 for r in rows))
stats=[];results=[];arr={}
for k in 'ABCDEF':
 for seed in [2701,2702,2703]:
    net=Decision();net.load_state_dict(t.load(f'models/{k}{seed}.pt',weights_only=True));net.eval()
    z=net.encode(X)
    sd=t.nn.functional.normalize(z).std(0).mean()*32**.5
    s=t.linalg.svdvals(z);p=s/s.sum();rank=t.exp(-sum(p*p.log()))
    chosen=[]
    for c in cases:
        rows=c['rows'];steps=rows[1]['steps']
        action=net.choose(steps[:1])[0]
        if action and len(steps)>1:action=net.choose(steps[:2])[0]
        r=rows[action];chosen.append(r)
        results.append(dict(group=k,seed=seed,id=c['id'],obj=c['obj'],**{j:v for j,v in r.items() if j!='steps'}))
    arr[k,seed]=chosen
    stats.append(dict(group=k,seed=seed,rank=float(rank),std_ratio=float(sd),**score(chosen),**decode(net.encode(P))))
save('by_seed',stats);save('decisions',results)
summary=[];ref=np.array([[r['ok'] for r in arr['A',s]] for s in range(2701,2704)])
ix=np.random.default_rng(2701).integers(8,size=(10000,8))
for k in 'ABCDEF':
 a=[v for v in stats if v['group']==k]
 d=np.array([[r['ok'] for r in arr[k,s]] for s in range(2701,2704)])-ref
 ci=np.percentile(d.mean(0).reshape(8,18).mean(1)[ix].mean(1)*100,[2.5,97.5])
 common=[(u['slip'],v['slip']) for s in range(2701,2704) for u,v in zip(arr[k,s],arr['A',s]) if u['air_ms'] and v['air_ms']]
 summary.append(dict(group=k,**{j:np.mean([v[j] for v in a]) for j in ['rank','std_ratio','mass_g','friction','omega']},**score([v for v in results if v['group']==k]),gain=int((d>0).sum()),loss=int((d<0).sum()),delta_pp=d.mean()*100,lo=ci[0],hi=ci[1],paired_slip_median=np.median([u-v for u,v in common])))
save('summary',summary)
print('fixed',*[score([c['rows'][a] for c in cases]) for a in [0,1,2]])
print('oracle',sum(any(r['ok'] for r in c['rows']) for c in cases))
ref160=np.array([c['rows'][2]['ok'] for c in cases])
for k in 'ABCDEF':
 d=np.array([[r['ok'] for r in arr[k,s]] for s in range(2701,2704)])-ref160
 print(k,'minus fixed160 pp',d.mean()*100,np.percentile(d.mean(0).reshape(8,18).mean(1)[ix].mean(1)*100,[2.5,97.5]))
