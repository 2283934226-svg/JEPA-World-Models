"""All rows use the same 10,000 draws of independent scene groups."""
from score import read,write
import numpy as np
s=read('scores')
with np.load('clusters.npz') as z:num,den=z['num'],z['den']
n=num.shape[1]
assert n==6400 and len(num)==len(s)
np.testing.assert_allclose(num.sum(1)/den.sum(1),[float(r['mean']) for r in s],rtol=0,atol=1e-11)
D,idx=np.unique(den,axis=0,return_inverse=True)
X=np.concatenate([num,D],axis=0).T.copy()
rng=np.random.default_rng(43240)
dist=np.empty((10000,len(s)))
for b in range(0,10000,200):
    w=rng.multinomial(n,np.full(n,1/n),size=200).astype(float)
    out=w@X
    d=out[:,len(s):][:,idx]
    assert np.all(d>0)
    dist[b:b+200]=out[:,:len(s)]/d
lo,hi=np.percentile(dist,[2.5,97.5],axis=0)
rows=[dict(**r,lo=l,hi=h) for r,l,h in zip(s,lo,hi)]
write('effects',rows)
def get(zone,model,key):
    return next(i for i,r in enumerate(s) if (r['zone'],r['model'],r['metric'])==(zone,model,key))
main=rows[get('wrong','GRU-JEPA','within10')]
print(main)
print('primary pass',min(float(main[k]) for k in ['lo','2701','2702','2703'])>.5)
extra=[]
def compare(m,name,keys,weights):
    ix=[get(z,a,k) for z,a,k in keys]
    a=dist[:,ix]@weights
    r={k:np.array([float(s[j][k]) for j in ix])@weights for k in ['mean','2701','2702','2703']}
    extra.append(dict(model=m,metric=name,**r,lo=np.percentile(a,2.5),hi=np.percentile(a,97.5)))
for m in ['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN','raw']:
    compare(m,'macro_recall',[('hit',m,k) for k in ['back','quiet','forward']],[1/3]*3)
    if m!='raw':
        compare(m,'short_wrong_minus_right',[(z,m,'within10') for z in ['wrong','right']],[1,-1])
        compare(m,'wrong_fast_minus_slow',[('main',m,k) for k in ['wrong_fast','wrong_slow']],[1,-1])
    if m.endswith('JEPA'):
        for z,k in [('main','U'),('main','probe_flip'),('hit','time_mae'),('hit','joint5')]:
            compare(m,k+'_minus_base',[(z,b,k) for b in [m,m.split('-')[0]]],[1,-1])
write('comparisons',extra)
