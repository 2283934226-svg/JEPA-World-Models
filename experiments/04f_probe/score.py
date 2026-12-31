from pathlib import Path
import json, csv, math, sys
import numpy as np
from predict import sha
from models import MODELS,SEEDS,CONDITIONS

def write(path,rows):
    with open(path,'w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def score(split):
    root=Path(split)
    if split=='test':
        from lock import validate
        validate()
    folder=root/'pred'
    manifest=json.loads((folder/'manifest.json').read_text())
    assert len(manifest)==13
    for k,h in manifest.items():
        assert sha(folder/(k+'.npy'))==h
    # Only now read the saved action labels.
    y=np.load(root/'truth.npz')['y'][:,:,:,-1]
    f=np.load(root/'obs.npz')['f']
    delta=y[...,0]-y[...,1]
    gap=abs(delta)
    n=len(y)
    r=gap.max(-1,keepdims=True)-gap
    floor=r.mean(1).min(1)
    conflict=~(r<=1e-8).all(1).any(1)
    raw=np.load(root/'raw.npz')['pos'].reshape(n,2,2,-1)
    limit=raw[:,:,:,280:].reshape(n,2,2,10,160).max((2,4))>118
    probe=raw[:,:,:,160:280].reshape(n,2,2,2,60)
    pmax=abs(probe-raw[:,:,:,159,None,None]).max((2,4))
    phit=probe.max((2,4))>118
    order=f.argsort(1,kind='stable')[:,None,None,None,:]
    rows=[]; detail={}; losses={}
    for m in [*MODELS,'10NN','5N','farthest']:
        losses[m]=[]
        for s in SEEDS if m in MODELS else [0]:
            key=f'{m}_{s}' if s else m
            fixed=m in ('5N','farthest')
            if fixed:
                criterion=f if m=='5N' else abs(f-f[:,[-1]])
                pred=np.broadcast_to(criterion[:,None,None,None,:],(n,2,8,4,10))
            else:
                yy=np.load(folder/(key+'.npy')).astype(float)
                pred=abs(yy[...,0]-yy[...,1])
            ranked=np.take_along_axis(pred,order,-1).argmax(-1)
            j=np.take_along_axis(order,ranked[...,None],-1)[...,0]
            ix=np.arange(n)[:,None,None,None],np.arange(2)[None,:,None,None],j
            loss=r[ix]
            assert np.isfinite(loss).all()
            assert (loss.mean(1)[:,:,2:]>=floor[:,None,None]-1e-9).all()
            assert np.array_equal(j[:,0,:,2:],j[:,1,:,2:])
            losses[m].append(loss.mean((1,2)))
            fields=dict(regret=loss,optimal=loss<=1e-8,actual_gap=gap[ix],limit=limit[ix],
                        force=f[ix[0],j],candidate=j)
            if not fixed:
                fields.update(pred_gap=pred.max(-1),endpoint_mae=abs(yy-y[:,:,None,None,:,:]).mean((-1,-2)),
                    gap_mae=abs(yy[...,0]-yy[...,1]-delta[:,:,None,None,:]).mean(-1))
            for a,q in fields.items():
                detail[key+'_'+a]=q.astype(np.float32)
            for i,c in enumerate(CONDITIONS):
                rows.append(dict(model=m,seed=s,condition=c,**{k:float(fields[k][...,i].mean())
                    if k in fields else '' for k in ['regret','optimal','actual_gap','limit','force','pred_gap','endpoint_mae','gap_mae']}))
        losses[m]=np.stack(losses[m])
    write(root/'scores.csv',rows)
    np.savez_compressed(root/'cases.npz',**detail,probe_max_displacement=pmax,
                        probe_limit=phit,conflict=conflict,floor=floor)
    g={k:a[:,:,0]-a[:,:,1] for k,a in losses.items()}
    jj='GRU-JEPA'
    stat={'groups':n,'conflicts':int(conflict.sum()),'floor':float(floor.mean()),
          'mean_probe_mm':pmax.mean((0,1)).tolist(),'probe_limit_rate':phit.mean((0,1)).tolist()}
    if split=='dev':
        sd=float(g[jj].mean(0).std(ddof=1))
        stat.update(sd=sd,planned=max(600,math.ceil((1.96*sd/.025)**2)))
    contrasts={}
    for m,v in losses.items():
        contrasts[m+' H-P']=g[m]
        contrasts[m+' M-P']=v[:,:,2]-v[:,:,1]
        contrasts[m+' N-M']=v[:,:,3]-v[:,:,2]
    for base in ['GRU','MLP']:
        contrasts[base+' incremental']=g[base+'-JEPA']-g[base]
        contrasts[base+' P advantage']=losses[base][:,:,1]-losses[base+'-JEPA'][:,:,1]
    matrix=np.stack([q.mean(0) for q in contrasts.values()],1)
    rng=np.random.default_rng(42130)
    boot=np.concatenate([rng.multinomial(n,np.full(n,1/n),size=250)@matrix/n for _ in range(40)])
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    effects=[]
    for i,(k,q) in enumerate(contrasts.items()):
        effects.append(dict(effect=k,mean=q.mean(),low=lo[i],high=hi[i],
                       **{str(s):v for s,v in zip(SEEDS,q.mean(1))} if len(q)==3 else {}))
    write(root/'effects.csv',effects)
    bounds={r['effect']:r['low'] for r in effects}
    stat['H1']=bool(bounds['GRU-JEPA H-P']>.05 and bounds['GRU-JEPA M-P']>0)
    stat['H2']=bool(bounds['GRU incremental']>0) if stat['H1'] else 'not tested'
    (root/'result.json').write_text(json.dumps(stat,indent=2))
    print(stat)

if __name__=='__main__':
    score(sys.argv[1])
