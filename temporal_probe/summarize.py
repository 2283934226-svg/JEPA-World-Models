import csv, numpy as np,collections
from pathlib import Path
K=['JEPA','MLP','random','raw'];times=range(0,1441,80)
S=collections.defaultdict(list)
for r in csv.DictReader(open('metrics.csv')):
 S[r['cohort'],r['module'],r['target'],int(r['ms']),r['kind']].append(r)
def avg(c,m,a,h,k,b='r2'):
 return np.mean([float(r[b]) for r in S[c,m,a,h,k]])
F=collections.defaultdict(list)
for r in csv.DictReader(open('folds.csv')):
 if r['cohort']=='available':F[r['module'],r['target'],int(r['ms']),r['kind']].append(float(r['mae']))
rng=np.random.default_rng(749)
ix=rng.integers(8,size=(10000,8))
with open('paired.csv','w') as f:
 w=csv.writer(f);w.writerow(['module','target','ms','ref','gain2701','gain2702','gain2703','mean_MAE_reduction','lo','hi'])
 for m,a,h,k in F:
    if k=='JEPA':continue
    d=(np.array(F[m,a,h,k])-F[m,a,h,'JEPA']).reshape(3,8)
    w.writerow([m,a,h,k,*d.mean(1),d.mean(),*np.quantile(d.mean(0)[ix].mean(1),[.025,.975])])
with open('summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['cohort','module','target','ms','n','null_MAE',*[k+'_'+b for b in ['mae','r2'] for k in K]])
 for c,m,a,h,k in S:
    if k!='JEPA':continue
    w.writerow([c,m,a,h,S[c,m,a,h,k][0]['n'],avg(c,m,a,h,k,'base_mae'),*[avg(c,m,a,h,j,b) for b in ['mae','r2'] for j in K]])
for c in ('available','common'):
 for m in ['multi','gate']:
    for a in ['mass','mu','past','next','drift']:
        print(c,m,a,'  '.join(str(h)+' '+','.join('%.2f'%avg(c,m,a,h,k) for k in K) for h in [0,160,320,480,640,960,1280,1440] if a!='past' or h))
