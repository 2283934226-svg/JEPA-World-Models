"""Paired rerun changing only visible input normalization."""
from common import *
import copy
from multiprocessing import Pool
from torch import nn
def fit(key):
    name,s=key
    t.manual_seed(s)
    rng=t.Generator().manual_seed(s)
    net=Net(name)
    init=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    digest=hashlib.sha256()
    ema=copy.deepcopy(net).requires_grad_(False) if name.endswith('JEPA') else None
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    d=data('train')
    x=t.Tensor(d['x']).repeat_interleave(20,0)
    a=t.Tensor(d['f'][:,None,:].repeat(2,1).reshape(-1,1)-3)
    y=t.Tensor(truth('train').reshape(-1,8,2)/20)
    offsets=y.transpose(1,2).reshape(-1,8)
    speed=t.diff(offsets,dim=1,prepend=t.zeros(len(offsets),1))*3
    force=a.repeat_interleave(2,0).expand(-1,8)
    target_input=t.stack((speed,force),2).reshape(-1,2,8,2)
    log=[]
    for epoch in range(36):
        raw=t.from_numpy(TRAIN[epoch])
        z=t.from_numpy(scale(TRAIN[epoch],STATS))
        order=t.randperm(len(a),generator=rng)
        digest.update(order.numpy().tobytes())
        digest.update(raw.numpy().tobytes())
        sums=np.zeros(2)
        for i in order.split(64):
            idx=i.repeat_interleave(4)
            pred,h=net(x[idx],a[idx],z[i//10].reshape(-1,8))
            task=(pred-y[idx,-1]).square().mean()
            aux=t.zeros(())
            if ema:
                with t.no_grad():
                    target=ema.encode(target_input[i].reshape(-1,8,2)).reshape(-1,2,32).mean(1)
                aux=(h-target.repeat_interleave(4,0)).square().mean()
            loss=task+.1*aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema:
                with t.no_grad():
                    for p,q in zip(ema.parameters(),net.parameters()):
                        p.lerp_(q,.03)
            sums+=len(i)*np.array([task.item(),aux.item()])
        assert np.isfinite(sums).all()
        log.append((sums/len(a)).tolist())
        if (epoch+1)%6==0:
            print(name,s,epoch+1,'/36',log[-1],flush=True)
    with t.no_grad():
        zz=z[:,2:].reshape(-1,8)
        pred=net(x[::10].repeat_interleave(2,0),a[::10].repeat_interleave(2,0),zz)[0]
        p=pred.reshape(-1,2,2,2)
        assert t.equal(p[:,0],p[:,1])
    t.save(net.state_dict(),f'weights/{name}_{s}.pt')
    return dict(model=name,seed=s,init=init,order_noise=digest.hexdigest(),mse=log)

if __name__=='__main__':
    TRAIN,STATS=train_inputs()
    np.save('stats.npy',STATS)
    Path('weights').mkdir()
    with Pool(6) as pool:
        audit=pool.map(fit,[(m,s) for s in SEEDS for m in MODELS])
    for s in SEEDS:
        rows=[r for r in audit if r['seed']==s]
        assert len({r['order_noise'] for r in rows})==1
        for b in ('GRU','MLP'):
            assert len({r['init'] for r in rows if r['model'].startswith(b)})==1
    prior=json.loads((BASE/'weights/audit.json').read_text())
    for a,b in zip(prior,audit):
        for k in ('model','seed','init','order_noise'):
            assert a[k]==b[k],k
    Path('weights/audit.json').write_text(json.dumps(audit,indent=2))
