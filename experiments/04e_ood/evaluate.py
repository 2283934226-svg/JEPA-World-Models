"""Frozen inference and paired comparisons. Run from 04e_ood."""
import csv, math
import numpy as np
import torch as t
from train import SOURCE, MODELS, SEEDS, restore

OOD=('mass','low_mu','high_mu','spring','joint')
DOMAINS=('ID',*OOD,'twin')
METRICS=('regret_mm','optimal','gap_mae_mm','endpoint_mae_mm','expected_order','gap_mm')
RULES=('5N','farthest')
METHODS=(*RULES,'1NN','10NN',*MODELS)

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def get_preds(x,f,old):
    train=old['history'][1:601].reshape(600,-1)
    std=train.std(0)
    dist=np.linalg.norm((x.reshape(120,1,-1)-train)/std,axis=-1)
    targets=old['position'][1:601]
    targets=targets[:,:,:,-1]-targets[:,0:1,0:1,8]
    near=dist.argsort(1)
    yield '1NN',0,targets[near[:,0]]
    yield '10NN',0,targets[near[:,:10]].mean(1)
    for name in MODELS:
        for s in SEEDS:
            with t.no_grad():
                net=restore(name,s)
                y,_=net(t.Tensor(x).repeat_interleave(10,0),t.Tensor(f.reshape(-1,1)-3))
                yield name,s,y.numpy().reshape(120,10,2)*20

def measure(y,p,j):
    ix=(np.arange(len(p)),j)
    delta=p[:,:,0]-p[:,:,1]
    achieved=abs(delta[ix])
    regret=abs(delta).max(1)-achieved
    if y is None:
        nan=np.full(len(p),np.nan)
        return np.stack([regret,regret<1e-8,nan,nan,nan,achieved],1)
    pred=y[:,:,0]-y[:,:,1]
    acc=[.5*(1+math.erf(d/4)) for d in np.sign(pred[ix])*delta[ix]]
    return np.stack([regret,regret<1e-8,abs(pred-delta).mean(1),
                     abs(y-p).mean((1,2)),acc,achieved],1)

def diagnose(ref,twin):
    # A deterministic policy sees the exact same input in both hidden worlds.
    a,b=ref,twin
    ga=a[:,:,0]-a[:,:,1]
    gb=b[:,:,0]-b[:,:,1]
    def loss(g):
        return abs(g).max(1,keepdims=True)-abs(g)
    return dict(disagree=(abs(ga).argmax(1)!=abs(gb).argmax(1)).mean(),
                irreducible_regret_mm=((loss(ga)+loss(gb))*.5).min(1).mean(),
                gap_mae_floor_mm=abs(ga-gb).mean()/2,
                endpoint_mae_floor_mm=abs(a-b).mean()/2)

def summarize(results):
    rows=[]; scores=[]; effects=[]
    for domain in (*DOMAINS,'OOD'):
        for n in METHODS:
            vals=results[domain,n] if domain!='OOD' else np.stack([results[d,n] for d in OOD]).mean(0)
            avg=vals.mean(1)
            for s,v in zip(SEEDS if n in MODELS else [0],avg):
                scores.append(dict(domain=domain,method=n,seed=s,**dict(zip(METRICS,v))))
            rows.append(dict(domain=domain,method=n,**dict(zip(METRICS,avg.mean(0)))))
    write('summary.csv',rows);write('seeds.csv',scores)
    # Matched resampling. ID vs spring is not treated as independent in any contrast.
    rng=np.random.default_rng(420051)
    weights={d:rng.multinomial(120,[1/120]*120,size=10000)/120 for d in DOMAINS}
    contrasts=[(base+suffix,base) for base in ('MLP','GRU') for suffix in ('-JEPA','-Diff','-Traj')]
    contrasts += [(base,ref) for base in MODELS for ref in ("10NN","5N")]
    for n,m in contrasts:
        boot={};seed_diff={}
        for d in DOMAINS:
            delta=results[d,n]-results[d,m]
            boot[d]=weights[d]@delta.mean(0)
            seed_diff[d]=delta.mean(1)
        for group in (boot,seed_diff):
            group['OOD']=np.mean([group[d] for d in OOD],axis=0)
        for d,s in seed_diff.items():
            lo,hi=np.quantile(boot[d],[.025,.975],axis=0)
            for i,k in enumerate(METRICS):
                if not np.isfinite(lo[i]):
                    continue
                effects.append(dict(domain=d,method=n,reference=m,metric=k,mean=s[:,i].mean(),
                                    low=lo[i],high=hi[i],**dict(zip(map(str,SEEDS),s[:,i]))))
    write('effects.csv',effects)

def main():
    old=np.load(SOURCE)
    ref=np.load('../04d_nonlinear/predictions.npz')
    d=np.load('eval.npz')
    records=[]; results={}; predictions={};truth={}
    for dom in DOMAINS:
        x=d[dom+'_history'];f=d[dom+'_force'];pos=d[dom+'_position']
        p=pos[:,:,:,-1]-pos[:,0:1,0:1,8]
        truth[dom]=p
        for n,s,y in [('5N',0,None),('farthest',0,None),*get_preds(x,f,old)]:
            if y is None:
                j=np.full(120,8) if n=='5N' else abs(f-f[:,[-1]]).argmax(1)
            else:
                key=f'{n}_{s}'
                if dom=='ID' and n in MODELS[:4]:
                    np.testing.assert_allclose(y,ref[key],atol=1e-5,rtol=1e-6)
                if dom=='twin':
                    np.testing.assert_array_equal(y,predictions['ID_'+key])
                predictions[dom+'_'+key]=y
                j=abs(y[:,:,0]-y[:,:,1]).argmax(1)
            r=measure(y,p,j)
            results.setdefault((dom,n),[]).append(r)
            for i,v in enumerate(r):
                records.append(dict(domain=dom,pair=i,method=n,seed=s,candidate=j[i],
                                  force_N=f[i,j[i]],**dict(zip(METRICS,v))))
        print('verified',dom,flush=True)
    write('cases.csv',records)
    write('identifiability.csv',[diagnose(truth['ID'],truth['twin'])])
    np.savez_compressed('predictions.npz',**predictions)
    summarize({k:np.array(v) for k,v in results.items()})
if __name__=='__main__':
    main()
