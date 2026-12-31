import sys,copy,csv
from pathlib import Path
old=Path('../04f2_diagnosis')
sys.path.insert(0,str(old.resolve()))
from common import *
from infer import measurements
from multiprocessing import Pool
from torch import nn
def digest(net):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.state_dict().values())).hexdigest()
@t.no_grad()
def hidden(net,d,z):
    h=net.encode(t.from_numpy(d['x']))
    n=len(z)
    a=t.from_numpy(d['f']-3)
    inp=t.cat([h.repeat_interleave(n//len(h),0)[:,None].expand(-1,10,-1),
             a.repeat_interleave(n//len(h),0)[:,:,None],t.from_numpy(z)[:,None].expand(-1,10,-1)],-1)
    return net.dyn(inp)
def fit(key):
    m,s=key
    name=m+'_'+str(s)
    net=Net(m)
    net.load_state_dict(t.load(old/f'weights/{name}.pt',weights_only=True))
    net.double().requires_grad_(False).eval()
    init=digest(net)
    t.manual_seed(s)
    end=nn.Linear(32,2).double()
    b=nn.Linear(32,1).double()
    c=copy.deepcopy(b)
    assert digest(b)==digest(c)
    heads=nn.ModuleList([end,b,c])
    opt=t.optim.AdamW(heads.parameters(),lr=.002,weight_decay=.01)
    gen=t.Generator().manual_seed(s)
    y=t.from_numpy(truth('train')[:,:,:,-1].reshape(1200,10,2)/20)
    gap=(y[:,:,0]-y[:,:,1]).abs()
    hist=[]; sh=hashlib.sha256()
    for e in range(36):
        x=hidden(net,tr,train[e,:,1])
        assert not x.requires_grad
        perm=t.randperm(len(x),generator=gen)
        sh.update(perm.numpy().tobytes())
        sh.update(train[e,:,1].tobytes())
        loss=np.zeros(3)
        for i in perm.split(40):
            a=x[i];r=c(a).squeeze(-1)-gap[i]
            pair=(r-r.mean(1,keepdim=True)).square().mean()
            if e==0:
                assert t.allclose(pair,.5*(r[:,:,None]-r[:,None,:]).square().mean())
            ls=t.stack([(end(a)-y[i]).square().mean(),(b(a).squeeze(-1)-gap[i]).square().mean(),pair])
            opt.zero_grad();ls.sum().backward();opt.step()
            loss+=ls.detach().numpy()/30
        assert np.isfinite(loss).all()
        hist.append(loss.tolist())
        f=Path(name+'.tmp')
        f.write_text(json.dumps(dict(epoch=e+1,loss=hist)))
        f.replace(name+'.json')
        if (e+1)%6==0:print(name,e+1,loss,flush=True)
    assert init==digest(net) and all(p.grad is None for p in net.parameters())
    t.save(heads.state_dict(),f'weights/{name}.pt')
    return dict(name=name,before=init,after=digest(net),batch_data=sh.hexdigest(),fitted=digest(heads))
def score(key):
    m,s=key
    with t.no_grad():
        def prior(model):
            y=np.load(old/f'pred/{model}_std_{s}.npy')[:,:,:,1].astype(float)
            return abs(y[...,0]-y[...,1])
        if m=='10NN':
            np.save(f'scores/10NN_{s}.npy',prior(m)[None]);return
        name=m+'_'+str(s)
        net=Net(m);net.load_state_dict(t.load(old/f'weights/{name}.pt',weights_only=True))
        net.double().requires_grad_(False).eval()
        heads=nn.ModuleList([nn.Linear(32,k) for k in [2,1,1]]).double()
        heads.load_state_dict(t.load(f'weights/{name}.pt',weights_only=True))
        assert digest(heads)==audit[name]['fitted'] and digest(net)==audit[name]['before']
        z=scale(measurements(s),stats)[:,:,:,1]
        def run(z):
            x=hidden(net,dv,z.reshape(-1,8))
            a=(net.head(x)*20).float().double()
            e,b,c=[h(x)*20 for h in heads]
            return t.stack([(a[:,:,0]-a[:,:,1]).abs(),(e[:,:,0]-e[:,:,1]).abs(),
                            b.squeeze(-1),c.squeeze(-1)]).reshape(4,200,2,8,10).numpy()
        pred=run(z)
        np.testing.assert_array_equal(pred[0],prior(m))
        alt=run(z[:,::-1].copy())
        np.testing.assert_allclose(pred[:,:,::-1],alt,rtol=0,atol=1e-10)
        assert np.array_equal(pred[:,:,::-1].argmax(-1),alt.argmax(-1))
        print(name,'swap error',abs(pred[:,:,::-1]-alt).max(),flush=True)
        assert np.isfinite(pred).all()
        np.save(f'scores/{name}.npy',pred)
if __name__=='__main__':
    jobs=[(m,s) for s in SEEDS for m in MODELS]
    tr=data('train')
    train,stats=train_inputs()
    np.testing.assert_array_equal(stats,np.load(old/'stats.npy'))
    train=scale(train,stats)
    if '--score-only' in sys.argv:
        audit=json.loads(Path('audit.json').read_text())
    else:
        Path('weights').mkdir()
        with Pool(3) as pool:
            rows=pool.map(fit,jobs,chunksize=1)
        for s in SEEDS:
            assert len({r['batch_data'] for r in rows if r['name'].endswith(str(s))})==1
        audit={r['name']:r for r in rows}
        Path('audit.json').write_text(json.dumps(audit,indent=2))
    Path('phase.txt').write_text('表征冻结检查通过    复算原预测并交换两个世界的试探响应')
    dv=data('dev')
    Path('scores').mkdir(exist_ok=True)
    with Pool(3) as pool: pool.map(score,jobs+[('10NN',s) for s in SEEDS])
    Path('phase.txt').write_text('评分头训练及响应互换复核完成    正在汇总配对结果')
