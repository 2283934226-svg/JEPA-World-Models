"""4F-6. Read only 4F-5 world, matched weights, predictions and decisions."""
from pathlib import Path
import numpy as np,csv,json
src=Path('../04f5_match')
def save(file,rows):
    with open(file+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(file):return list(csv.DictReader(open(file+'.csv')))
def array(file):return dict(np.load(src/(file+'.npz')))
d=array('pool');a=array('match');old=array('decisions')
models=list(map(str,old['models'][:5]));seeds=list(map(int,old['seeds']))
assert seeds==[2701,2702,2703] and models==['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
n=3200;N=n*6;ids=np.arange(N);grp=ids//6;lev=ids//2%3;world=ids%2
lim=d['limits'][1:][lev]
F=d['f'][grp];y=d['y'][:,1:].reshape(N,10,2)
def gap(p):return np.abs(p[...,0]-p[...,1])
g=gap(y);order=np.argsort(-g,axis=1);u,v,k=order[:,:3].T
delta=g[ids,u]-g[ids,v]
assert min(delta)>=1e-8 and min(g[ids,v]-g[ids,k])>=1e-8
hit=d['active'][:,1:].reshape(N,10)
touch=hit[ids,u]|hit[ids,v]
pk=d['peak'][:,1:].reshape(N,10,2).max(-1)
clearance=lim-np.maximum(pk[ids,u],pk[ids,v])
weights={m:a[m].ravel()/3 for m in ['CR','raw','KR']}
cell=(2*a['C']+a['R']).ravel()
bins=[.1,.5,1,2];dbin=np.digitize(delta,bins)
masks={'all':np.ones(N,bool),'active':touch,'near':~touch&(clearance<=2),'far':~touch&(clearance>2),'boundary':touch|(clearance<=2),'CR11':cell==3,'CR01':cell==1,'CR00':cell==0}
masks.update({f'margin{i}':dbin==i for i in range(5)})
masks.update({f'limit{i}':lim==i for i in (128,152,180)})
for r in (1,5):
    masks[f'boundary{r}']=touch|(clearance<=r)
    masks[f'far{r}']=~masks[f'boundary{r}']
def pred(m,s):return np.load(src/'pred'/f'{m}_{s}.npy',mmap_mode='r').reshape(N,8,10,2)
def choose(p,f):
    return np.where(p==p.max(-1,keepdims=True),f,np.inf).argmin(-1)
def analyze(i,j):
    m,s=models[i],seeds[j]
    p=pred(m,s)
    assert np.isfinite(p).all()
    b=gap(p);ch=choose(b,F[:,None])
    np.testing.assert_array_equal(ch,old['choice'][i,j].reshape(N,8))
    inv=np.arange(9,-1,-1)
    assert np.array_equal(ch,inv[choose(b[...,inv],F[:,None,inv])])
    loss=g[ids,u,None]-g[ids[:,None],ch]
    np.testing.assert_allclose(loss,old['loss'][i,j].reshape(N,8),atol=1e-12,rtol=0)
    first,second=b[ids,:,u],b[ids,:,v]
    right=(first>second)|((first==second)&(F[ids,u,None]<F[ids,v,None]))
    e1=first-g[ids,u,None];e2=second-g[ids,v,None]
    np.testing.assert_allclose(first-second,delta[:,None]+e1-e2,rtol=0,atol=1e-11)
    good=ch==u[:,None];A=ch==v[:,None];B=~right&~A;C=right&~good
    assert not (good&~right).any() and not (A&right).any()
    assert (good.astype(int)+A+B+C==1).all()
    dp=p[ids,:,u]-p[ids,:,v];dt=(y[ids,u]-y[ids,v])[:,None]
    err=np.linalg.norm(dp-dt,axis=-1)
    cos=(dp*dt).sum(-1)/(np.linalg.norm(dp,axis=-1)*np.linalg.norm(dt,axis=-1)+1e-12)
    out=dict(pair=right,top1=good,L=loss,pA=A,pB=B,pC=C,LA=loss*A,LB=loss*B,LC=loss*C,
             effect_error=err,cos=cos,common=abs(e1+e2)*.5,differential=abs(e2-e1),tie=first==second)
    assert np.allclose(out['LA']+out['LB']+out['LC'],loss)
    return np.stack([v.mean(1) for v in out.values()],-1),list(out),out
def support(w):
    gw=w.reshape(n,6).sum(1)
    return dict(mass=w.sum(),world_limits=(w>0).sum(),groups=(gw>0).sum(),ess=gw.sum()**2/(gw@gw))
def main():
    assert np.array_equal(choose(g,F),u)
    rows=[];curves=[];store=[]
    for i,m in enumerate(models):
        vec=[]
        for j,s in enumerate(seeds):
            mat,cols,raw=analyze(i,j);vec.append(mat)
            for err in ['effect_error','common','differential']:
                for r in range(5):
                    w=weights['CR'][:,None]*(np.digitize(raw[err],bins)==r)/8
                    curves.append(dict(model=m,seed=s,error=err,bin=r,mass=w.sum(),**{col:np.sum(w*raw[col])/w.sum() if w.sum() else '' for col in ['pair','top1','L']}))
        X=np.stack(vec);store.append(X)
        for method,W in weights.items():
            for zone,mask in masks.items():
                if method!='CR' and zone!='all':continue
                w=W*mask
                if not w.sum():continue
                values=np.einsum('snd,n->sd',X,w/w.sum())
                for seed,t in zip([*seeds,'avg'],[*values,values.mean(0)]):
                    rows.append(dict(model=m,method=method,zone=zone,seed=seed,**support(w),**dict(zip(cols,t))))
        print(m,'checked',flush=True)
    save('scores',rows);save('error_bins',curves)
    np.savez_compressed('world_metrics.npz',X=store,cols=cols,models=models,seeds=seeds,
        first=u,second=v,delta=delta,touch=touch,clearance=clearance,cell=cell)
    summaries=[r for r in rows if r['seed']=='avg' and r['zone']=='all']
    for row in summaries:
        ref=next(t for t in read(str(src/'summary')) if t['method']==row['method'] and t['limit']=='avg' and t['model']==row['model'])
        np.testing.assert_allclose([row['top1'],row['L']],[float(ref['hit']),float(ref['L'])],rtol=0,atol=1e-11)
    save('summary',summaries)
    for t in summaries:
        if t['method']=='CR': print(t['model'],{k:round(t[k],5) for k in cols})
if __name__=='__main__':main()
