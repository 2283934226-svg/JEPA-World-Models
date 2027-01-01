from pathlib import Path
from multiprocessing import Pool
import sys,copy,hashlib,json
sys.path.insert(0,'../04f2_diagnosis')
from common import *
from infer import measurements
from torch import nn
from simulate import publish,limits
def network(m):
    net=Net(m)
    net.dyn[0]=nn.Linear(43,64)
    return net
def sig(net):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in net.parameters())).hexdigest()
def fit(job):
    model,s,arm=job;name=f'{model}_{s}_{arm}'
    t.manual_seed(s);g=t.Generator().manual_seed(s)
    net=network(model);init=sig(net)
    ema=copy.deepcopy(net).requires_grad_(False) if model.endswith('JEPA') else None
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    hist=t.Tensor(tr['x']).repeat_interleave(60,0)
    # Flattened in group, limit, world, candidate order
    act=t.Tensor(tr['f']-3)[:,None,:].expand(-1,6,-1).reshape(-1,1)
    idx=t.arange(len(act));world=idx//60*2+idx//10%2
    lv=t.Tensor([[-1,1],[0,1],[1,1]])[idx//20%3] if arm=='true' else t.zeros(len(idx),2)
    y=t.Tensor(target.reshape(-1,8,2)/20.)
    motion=y.transpose(1,2).reshape(-1,8)
    speed=t.diff(motion,prepend=t.zeros(len(motion),1),dim=1)*3
    future=t.stack([speed,act.repeat_interleave(2,0).expand(-1,8)],2).reshape(-1,2,8,2)
    log=[];sh=hashlib.sha256()
    for e in range(36):
        z=t.cat((t.from_numpy(ztrain[e])[world],lv),1)
        order=t.randperm(len(act),generator=g)
        sh.update(order.numpy().tobytes());sh.update(z[:,:8].numpy().tobytes())
        costs=t.zeros(2)
        for i in order.split(240):
            pred,h=net(hist[i],act[i],z[i])
            task=(pred-y[i,-1]).square().mean()
            aux=t.zeros(())
            if ema:
                with t.no_grad():goal=ema.encode(future[i].reshape(-1,8,2)).reshape(-1,2,32).mean(1)
                aux=(goal-h).square().mean()
            opt.zero_grad();(task+.1*aux).backward();opt.step()
            if ema:
                with t.no_grad():
                    for v,w in zip(ema.parameters(),net.parameters()):v.lerp_(w,.03)
            costs+=t.stack([task.detach(),aux.detach()])
        assert t.isfinite(costs).all()
        log.append((costs/150).tolist())
        publish(name,{'n':e+1,'loss':log})
        if (e+1)%9==0:print(name,e+1,log[-1],flush=True)
    t.save(net.state_dict(),'weights/'+name+'.pt')
    return dict(model=model,seed=s,arm=arm,init=init,order_data=sh.hexdigest(),final=sig(net),loss=log)
if __name__=='__main__':
    tr=data('train');db=np.load('train.npz')
    assert list(db['limits'])==limits[:3]
    target=db['y'];assert target.shape==(600,3,2,10,8,2)
    a,stats=train_inputs();ztrain=scale(a,stats)[:,:,1,:].copy()
    Path('weights').mkdir();np.save('stats.npy',stats)
    Path('live/phase').write_text('正在配对训练 24 份网络    ·    表中显示完成轮数，末轮固定评估')
    with Pool(8) as pool:rows=pool.map(fit,[(m,s,k) for s in SEEDS for m in MODELS for k in ('true','hidden')],chunksize=1)
    for s in SEEDS:
        r=[v for v in rows if v['seed']==s]
        assert len({v['order_data'] for v in r})==1
        for family in ('MLP','GRU'):
            assert len({v['init'] for v in r if v['model'].startswith(family)})==1
    Path('audit.json').write_text(json.dumps(rows))
    Path('live/phase').write_text('配对训练通过    ·    准备核验各模型的真实、隐藏和错排输入')
