import torch as t,numpy as np,json,copy
from torch import nn
t.set_num_threads(1)
train,test=[np.load(g+'.npz') for g in ('train','test')]
assert np.array_equal(train['act'],test['act'][:480])
assert not set(map(tuple,train['x'][:,:4]))&set(map(tuple,test['x'][:,:4]))
rows=list(map(json.loads,open('train.jsonl')))
assert np.array_equal(train['keys'],[[r['i'],r['k'],r['j']] for r in rows])
def tensor(v):return t.tensor(np.array(v),dtype=t.float32)
def norm(name):
    x,y=tensor(train[name]),tensor(test[name])
    return [((z-x.mean(0))/x.std(0).clamp_min(1e-6)).clip(-4,4) for z in (x,y)]
x,xt=norm('x');a,at=norm('act')
y=tensor([[r['ok'],int(r['phase'] in ('Approach','Close'))] for r in rows])
valid=tensor([r['at']==16 for r in rows]).bool()
f=tensor([r['future'] or [0.]*18 for r in rows])
f=((f-f[valid].mean(0))/f[valid].std(0).clamp_min(.05)).clip(-4,4)
def state(x,f=None):
    return t.cat([x,t.zeros(len(x),18) if f is None else f],1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(27,64),nn.SiLU(),nn.Linear(64,32),nn.LayerNorm(32))
        self.pred=nn.Sequential(nn.Linear(32+a.size(1),64),nn.SiLU(),nn.Linear(64,32))
        self.head=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,x,a):
        h=self.enc(state(x));z=h+self.pred(t.cat([h,a],1))
        return self.head(z),z
def fit(seed,method):
    t.manual_seed(seed);net=Net();target=copy.deepcopy(net.enc).requires_grad_(False)
    opt=t.optim.AdamW(net.parameters(),lr=.003)
    for ep in range(45):
        for b in t.randperm(len(y)).split(96):
            logits,z=net(x[b],a[b])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y[b])
            if method=='JEPA':
                mask=valid[b];goal=target(state(x[b],f[b]))
                loss=loss+.35*(goal[mask]-z[mask]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            with t.no_grad():
                for p,q in zip(target.parameters(),net.enc.parameters()):p.lerp_(q,.02)
    t.save(net.state_dict(),f'early_{method}_{seed}.pt')
    with t.no_grad():
        order=np.random.default_rng(seed).permutation(len(xt))
        pred=net(xt[order],at[order])[0].sigmoid()[np.argsort(order)]
        assert t.allclose(pred,net(xt,at)[0].sigmoid(),atol=1e-5)
        return pred.numpy()
if __name__=='__main__':
    out={}
    for s in [2701,2702,2703]:
        for m in ['MLP','JEPA']:
            out[f'{m}_{s}']=fit(s,m);print(s,m,flush=True)
    np.savez('early.npz',**out)
