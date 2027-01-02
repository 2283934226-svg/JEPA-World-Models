"""Resample complete twin groups, not individual actions or draws."""
from score import *
a=np.load('cluster.npz');nums=a['num'];den=a['den'];keys=list(a['keys'])
assert list(a['names'])==names and np.all((den>0).sum(0)>=40)
comparisons=[('GRU-JEPA',b) for b in ['raw','GRU_random','GRU','GRU-JEPA_head','GRU-JEPA_distance','GRU-JEPA_native']]+[('MLP-JEPA',b) for b in ['MLP','MLP_random','raw']]+[('GRU','raw'),('MLP','raw')]
def metrics(num,base):
    x=num/base[:,None,:]
    return np.concatenate((x,.5*(x[:,:,:1]+x[:,:,1:2])),axis=-1)
means=metrics(nums.sum(2).transpose(1,0,2),np.tile(den.sum(0),(3,1)))
matrix=nums.mean(1).transpose(1,0,2).reshape(n,-1)
rng=np.random.default_rng(42940)
boots=[]
for _ in range(40):
    w=rng.multinomial(n,np.full(n,1/n),size=250).astype(float)
    boots.append(metrics((w@matrix).reshape(len(w),len(names),-1),w@den))
boots=np.concatenate(boots)
rows=[]
for j,(m,b) in enumerate([(m,None) for m in names]+comparisons):
    x=means[:,names.index(m)].copy();v=boots[:,names.index(m)].copy()
    if b:
        x-=means[:,names.index(b)];v-=boots[:,names.index(b)]
    lo,hi=np.percentile(v,[2.5,97.5],axis=0)
    for k,key in enumerate(keys+['BA']):
        rows.append(dict(source=m,reference=b or '',metric=key,mean=x[:,k].mean(),lo=lo[k],hi=hi[k],
                         **dict(zip(map(str,seeds),x[:,k]))))
save('effects',rows)
save('counts',[dict(metric=k,count=den[:,j].sum(),groups=(den[:,j]>0).sum()) for j,k in enumerate(keys)])
print('10,000 paired group resamples')
