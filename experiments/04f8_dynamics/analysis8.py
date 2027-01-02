"""4F-8. Canonical order [group, limit, world, (noise), force, slider]."""
import numpy as np, csv
from pathlib import Path
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
seeds=[2701,2702,2703]
d=dict(np.load('pool.npz'))
n=3200; N=6*n
i=np.arange(N); group=i//6;level=d['limits'][1:4][i//2%3]
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def diff(a):return a[...,1]-a[...,0]
def dis(a):return diff(abs(diff(a)))
def median(a):return np.median(a,axis=0)
y=d['y'][:,1:4,: ,7:9].reshape(N,2,2)
wide=np.broadcast_to(d['y'][:,4:5,:,7:9],(n,3,2,2,2)).reshape(N,2,2)
first=d['first'][:,1:4,:,7:9].reshape(N,2,2)
tail=d['tail'][:,1:4].reshape(N,2,2,3)
velocity=d['velocity'][:,1:4].reshape(N,2,2)
last=tail[...,2]-tail[...,0]
still=(abs(last)<=.10)&(abs(velocity)<=.01)
on=first>0
np.testing.assert_allclose(y[~on],wide[~on],atol=1e-7,rtol=0)
assert np.all((first>0).any(2)==d['active'][:,1:4,:,7:9].reshape(N,2))
main=on[:,:,0].all(-1)&~on[:,:,1].any(-1)
free=~on.any((1,2))
both=on.all((1,2))
new=~on[:,0].any(1)&on[:,1,0]&~on[:,1,1]
rest=~(main|free|both|new)
assert np.all(np.sum([main,free,both,new,rest],axis=0)==1)
t=first[:,0,0]
zones=dict(single=main,free=free,double=both,new=new,other=rest,
           early=main&(t<=100),middle=main&(t>100)&(t<=130),late=main&(t>130),
           hit5=on[:,1].any(1),all=np.ones(N,bool))
for level0 in [128,152,180]:zones[str(level0)]=main&(level==level0)
A=np.flatnonzero(level==128);D=np.flatnonzero(level==180)
pairs=main[A]&free[D];A=A[pairs];D=D[pairs]
assert np.array_equal(group[A],group[D]) and np.array_equal(A%2,D%2)
zones['tight']=np.isin(i,A);zones['loose']=np.isin(i,D)
td=dis(y);rev=td<-.1;flat=abs(td)<=.1
def counts(mask):return dict(count=int(mask.sum()),groups=len(np.unique(group[mask])))
def physical():
    out=[]
    for name,z in zones.items():
        if not z.any():continue
        a=y[z];b=wide[z];v=td[z]
        r=dict(zone=name,**counts(z),delta=v.mean(),wide=dis(b).mean(),reverse=rev[z].sum(),plateau=flat[z].sum(),
               swap=(diff(a).prod(1)<0).mean(),still_both_forces=still[z,:,0].all(1).mean())
        for h,k in enumerate(['light','heavy']):
            r[k+'_d']=diff(a[:,:,h]).mean();r[k+'_wide_d']=diff(b[:,:,h]).mean()
            for j,force in enumerate(['45','5']):
                p=k+force+'_'
                f=first[z,j,h];f=f[f>0]
                for field,x in [('x',a[:,j,h]),('still',still[z,j,h]),('last20',last[z,j,h]),('advance',last[z,j,h]>.1),('v',velocity[z,j,h])]:
                    r[p+field]=x.mean()
                r[p+'hit_ms']=f.mean() if len(f) else ''
        out.append(r)
    save('physics',out)
    save('cases',[dict(group=group[q]+1,world='AB'[q%2],limit=level[q],t45=first[q,0,0],t5=first[q,1,0],
        light45=y[q,0,0],light5=y[q,1,0],heavy45=y[q,0,1],heavy5=y[q,1,1],
        delta=td[q],wide=dis(wide[q]),light5_last20=last[q,1,0],heavy5_last20=last[q,1,1],
        light5_v=velocity[q,1,0],heavy5_v=velocity[q,1,1]) for q in i[main]])
def predict(m,s):
    return np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[:,:,:,:,7:9].reshape(N,8,2,2)
def metrics(P):
    T=y[:,None];e=P-T
    L=diff(e[...,0]);H=-diff(e[...,1])
    u=dis(P);B=u-td[:,None]
    C=diff(2*np.maximum(diff(P),0)-2*np.maximum(diff(T),0))
    np.testing.assert_allclose(B,L+H+C,rtol=0,atol=1e-10)
    v=dict(L=L,H=H,C=C,B=B,contrast=L-H,light_mae=abs(L),heavy_mae=abs(H),
        light_d=diff(P[...,0]),heavy_d=diff(P[...,1]),delta=u,mae=abs(B),
        reverse=u<-.1,plateau=abs(u)<=.1,grow=u>.1,swap=diff(P).prod(-1)<0,
        light45=e[...,0,0],heavy45=e[...,0,1],light5=e[...,1,0],heavy5=e[...,1,1],
        light45_mae=abs(e[...,0,0]),heavy45_mae=abs(e[...,0,1]),light5_mae=abs(e[...,1,0]),heavy5_mae=abs(e[...,1,1]))
    for k,h in [('L',0),('H',1)]:
        corrected=P.copy();corrected[...,h]=T[...,h];v0=dis(corrected)
        v['fix'+k+'_mae']=abs(v0-td[:,None]);v['fix'+k+'_rev']=v0<-.1
        v['fix'+k+'_bias']=v0-td[:,None]
    v['fix_diff']=v['fixH_mae']-v['fixL_mae']
    return np.stack([x.mean(1) for x in v.values()],1),list(v)
def analyze():
    rows=[];allv=[];preds=[]
    for m in models:
        values=[]
        for s in seeds:
            P=predict(m,s)
            V,fields=metrics(P);values.append(V)
            preds.append(P[main])
        X=np.stack(values);allv.append(X)
        for zone,z in zones.items():
            if not z.any():continue
            for s,v in zip([*seeds,'avg'],[*X,X.mean(0)]):
                row=dict(model=m,zone=zone,seed=s,**counts(z),**dict(zip(fields,v[z].mean(0))))
                for k,key,sub in [('recall','reverse',rev),('fixL_recall','fixL_rev',rev),('fixH_recall','fixH_rev',rev),('flat_recall','plateau',flat)]:
                    row[k]=v[z&sub,fields.index(key)].mean() if (z&sub).any() else ''
                rows.append(row)
    save('scores',rows);save('summary',[r for r in rows if r['seed']=='avg'])
    np.savez_compressed('measures.npz',values=np.array(allv),columns=fields,models=models,seeds=seeds)
    np.savez_compressed('single.npz',idx=i[main],pred=np.stack(preds).reshape(5,3,main.sum(),8,2,2),models=models,seeds=seeds)
if __name__=='__main__':
    physical()
    analyze()
