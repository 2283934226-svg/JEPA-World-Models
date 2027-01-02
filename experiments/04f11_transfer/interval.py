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
rng=np.random.default_rng(43140)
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
main=next(r for r in rows if (r['zone'],r['model'],r['variant'],r['metric'])==('main','GRU-JEPA','raw','gap'))
print(main)
print('primary pass',min(float(main[k]) for k in ['lo','2701','2702','2703'])>.5)
