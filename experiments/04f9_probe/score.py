"""Held-out analysis. All conditioning on simulator labels happens after inference."""
import csv,numpy as np
from pathlib import Path
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def table(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
n=3200
seeds=[2701,2702,2703]
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
names=np.load('probe_2701.npz').files+[m+'_native' for m in models]
db=dict(np.load('pool.npz'))
ix=np.arange(n*6);grp=ix//6;lim=db['limits'][1:4][ix//2%3]
def array(k):return db[k][n:,1:4].reshape(n*6,*db[k].shape[3:])
cap=lim-db['origin'][n:][grp]
T=cap[:,None,None]-array('y')
first=array('first')
hit=first[...,0]>0
main=hit.all(1)&~first[...,1].any(1)
late=main&(first[:,0,0]>130)
mid=main&(first[:,0,0]>100)&(first[:,0,0]<=130)
early=main&(first[:,0,0]<=100)
tail=array('tail')[:,:,0]
still=main&(abs(tail[:,:,2]-tail[:,:,0])<=.1).all(1)&(abs(array('velocity')[:,:,0])<=.01).all(1)
matched=hit[::2]!=hit[1::2]
switch=hit[:,0]!=hit[:,1]
def gapchange(x):return np.diff(np.ptp(x,axis=-1),axis=-1)[...,0]
td=gapchange(T)
zones={'all':np.ones(len(ix),bool),'single':main,'early':early,'middle':mid,'late':late,'resting':still,
       'nonrest':main&~still,'free':~(first>0).any((1,2)),'double':(first>0).all((1,2)),
       **{str(l):lim==l for l in [128,152,180]}}
def outputs(m,s):
    if m.endswith('_native'):
        value=cap[:,None,None,None]-np.load(f'pred/{m[:-7]}_{s}.npy',mmap_mode='r')[n:].reshape(-1,8,2,2)
        return -value[...,0],value
    r=np.load(f'pred/out_{m}_{s}.npy',mmap_mode='r').reshape(-1,8,2,3)
    return r[...,0],r[...,1:]
def win(x):return (x>1e-10)+.5*(abs(x)<=1e-10)
def ratios(score,v):
    assert np.isfinite(score).all() and np.isfinite(v).all()
    positive=(score>=0).mean(1)
    err=v-T[:,None];mae=np.abs(err).mean(1)
    g=gapchange(v); b=g-td[:,None]
    a=win((score[::2]-score[1::2])*np.where(hit[::2,None],1,-1)).mean(1)
    u=win((score[:,:,1]-score[:,:,0])*np.where(hit[:,1,None],1,-1)).mean(1)
    l=abs(np.diff(err[...,0],axis=-1)[...,0]).mean(1)
    return dict(tpr=(positive,hit),tnr=(1-positive,~hit),twins=(a,matched),switch=(u,switch),
        light_mae=(mae[...,0],np.ones_like(hit)),hit_mae=(mae[...,0],hit),heavy_mae=(mae[...,1],np.ones_like(hit)),
        single_mae=(abs(b).mean(1),main),single_reverse=((g<-.1).mean(1),main&(td<-.1)),
        single_L=(l,main),late_L=(l,late),still_L=(l,still),
        middle_L=(l,mid),late_hit=(positive,hit&late[:,None]),still_hit=(positive,hit&still[:,None]))
def div(x,z):return x[z].mean() if z.any() else np.nan
def score():
    registry=[];stats=[];samples=[];den={}
    for zone,z in zones.items():
        if not z.any():continue
        registry.append(dict(zone=zone,world_limits=int(z.sum()),groups=len(np.unique(grp[z])),actions=z.sum()*2,
                light_hits=hit[z].sum(),heavy_hits=(first[z,:,1]>0).sum(),reversal=(td[z]<-.1).sum(),
                actual_delta=td[z].mean(),light_remaining=T[z,:,0].mean()))
    save('physics',registry)
    for m in names:
        block=[];strata=[]
        for s in seeds:
            pred,v=outputs(m,s)
            out=ratios(pred,v)
            parts=[]
            for key,(a,b) in out.items():
                den[key]=b.reshape(n,-1).sum(1)
                parts.append((a*b).reshape(n,-1).sum(1))
            block.append(np.stack(parts,1))
            hits=(pred>=0).mean(1);err=v-T[:,None];ae=abs(err).mean(1);dg=gapchange(v)
            for zone,z in zones.items():
                if not z.any():continue
                tr=div(hits,z[:,None]&hit);tn=div(1-hits,z[:,None]&~hit)
                y=T[z,:,0]
                r=dict(method=m,seed=s,zone=zone,TPR=tr,TNR=tn,BA=(tr+tn)/2,light_mae=ae[z,:,0].mean(),
                    heavy_mae=ae[z,:,1].mean(),hit_mae=div(ae[...,0],z[:,None]&hit),light_R2=1-(err[z,...,0]**2).mean()/y.var(),
                    light_gain_mae=abs(np.diff(err[z,...,0],axis=-1)).mean(),gap_delta=dg[z].mean(),
                    gap_mae=abs(dg[z]-td[z,None]).mean(),rev_recall=div((dg<-.1).mean(1),z&(td<-.1)),
                    twin_rank=div(out['twins'][0],matched) if zone=='all' else np.nan,
                    switch_rank=div(out['switch'][0],switch) if zone=='all' else np.nan)
                strata.append(r);stats.append(r)
        samples.append(block)
        print(m,'scored',flush=True)
    avg=[]
    for m in names:
        for r in registry:
            sub=[x for x in stats if x['method']==m and x['zone']==r['zone']]
            avg.append(dict(method=m,zone=r['zone'],**{k:np.mean([v[k] for v in sub]) for k in list(sub[0])[3:]}))
    for r in stats+avg:
        for k,v in r.items():
            if not isinstance(v,str) and np.isnan(v):r[k]=''
    save('scores',stats);save('summary',avg)
    np.savez_compressed('cluster.npz',num=np.array(samples),den=np.stack(list(den.values()),1),keys=list(den),names=names,seeds=seeds)
if __name__=='__main__':score()
