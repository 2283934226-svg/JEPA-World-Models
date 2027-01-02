"""Post hoc contrast. Compare each world to itself at a looser evaluated limit."""
from study import *
r=np.load('metrics.npz')
X=r['X'];keys=list(r['cols'])
rows=[]
rng=np.random.default_rng(42741)
mats=[];meta=[]
for a,b in [(0,2),(0,1),(1,2)]:
    A=np.flatnonzero(level==L[a]);D=np.flatnonzero(level==L[b])
    mask=hit[A]&~hit[D];A=A[mask];D=D[mask]
    assert np.array_equal(group[A],group[D]) and np.array_equal(F[A],F[D])
    assert np.allclose(G[D],unlim[D])
    mat=np.zeros((n,6))
    diff=(X[:,:,A,keys.index('B')]-X[:,:,D,keys.index('B')]).mean(1)
    np.add.at(mat,group[A],np.column_stack([np.ones(len(A)),diff.T]))
    mats.append(mat)
    meta.append((a,b,A,D))
W=np.concatenate(mats,1)
boot=[]
for _ in range(20):
    counts=rng.multinomial(n,np.ones(n)/n,size=500).astype(float)
    z=(counts@W).reshape(-1,3,6)
    boot.append(z[:,:,1:]/z[:,:,[0]])
boot=np.concatenate(boot)
for j,(a,b,A,D) in enumerate(meta):
    for i,m in enumerate(models):
        v=X[i,:,:,keys.index('B')]
        est=(v[:,A]-v[:,D]).mean(1)
        lo,hi=np.quantile(boot[:,j,i],[.025,.975])
        rows.append(dict(tight=L[a],loose=L[b],model=m,worlds=len(A),groups=len(np.unique(group[A])),
            tight_delta=delta[A].mean(),loose_delta=delta[D].mean(),tight_B=v[:,A].mean(),
            loose_B=v[:,D].mean(),difference=est.mean(),lo=lo,hi=hi,**dict(zip(map(str,seeds),est))))
save('within',rows)
