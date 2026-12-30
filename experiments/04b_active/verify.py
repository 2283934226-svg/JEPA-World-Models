import numpy as np,csv
from pathlib import Path
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent
d=np.load(root/'pairs.npz')
F=d['force'];p=d['offsets_mm'];assert len(p)==721
assert np.max(abs(p[:,:,:,:9]))<1e-7
assert np.unique(d['parameters'],axis=0).shape[0]==721
rng=np.random.default_rng(40271)
order=rng.choice([-1,1],size=(721,1000))
noise=rng.normal(0,2,(721,1000,2))
pred={(r['model'],r['seed'],int(r['pair'])):float(r['pred_signed_mm']) for r in csv.DictReader(open(root/'predictions.csv')) if int(r['chosen'])}
stats=defaultdict(list)
with open(root/'blind.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['pair','model','seed','correct_of_1000'])
 for r in csv.DictReader(open(root/'decisions.csv')):
    m,s,i=r['model'],r['seed'],int(r['pair'])
    assert i==0 or i>600
    j=np.argmin(abs(F[i]-float(r['force_N'])))
    sign=np.sign(pred.get((m,s,i),F[i,j]-F[i,-1]))
    gap=p[i,j,0,-1]-p[i,j,1,-1]
    assert abs(abs(gap)-float(r['gap_mm']))<1e-8
    observed=gap*order[i]+noise[i,:,0]-noise[i,:,1]
    guess=np.sign(observed)*sign if sign else np.ones(1000)
    count=int(sum(guess==order[i]))
    w.writerow([i,m,s,count])
    if i:stats[m].append([abs(gap),int(r['optimal']),count/1000,F[i,j]])
for m,x in stats.items():
 x=np.array(x).reshape(-1,120,4)
 print(m,x.mean((0,1)),x[:,:,1].sum(1),Counter(x[:,:,3].flatten()).most_common(3))
for m in ('MLP','GRU'):
 delta=(np.array(stats['JEPA'])-np.array(stats[m])).reshape(3,120,4)[:,:,0].mean(0)
 print('JEPA minus',m,delta.mean(),np.quantile(rng.choice(delta,(10000,120)).mean(1),[.025,.975]))
