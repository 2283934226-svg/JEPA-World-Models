import sys
sys.path.insert(0,'../lift_gate')
from decision import Decision,t,nn,json,copy,Path
import torch.nn.functional as F
rows=list(map(json.loads,open('../lift_gate/train.jsonl')))
data=[([r['steps'][0],r['steps'][h]],r['action'],h,[r['stable'],r['ok'],r['risk']],r['future'] or [0]*26,r['future']!=None) for r in rows for h in range(min(len(r['steps']),2)) if h<=r['action']]
x,a,h,y,f,valid=[t.tensor(v,dtype=t.float32) for v in zip(*data)]
assert len(x)==1134
for seed in [2701,2702,2703]:
 for kind in 'ABCDEF':
    t.manual_seed(seed);net=Decision()
    net.mu.copy_(x[:,1].mean(0));net.sd.copy_(x[:,1].std(0).clamp_min(.02))
    ema=copy.deepcopy(net).requires_grad_(False)
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    for ep in range(36):
        for b in t.randperm(len(y)).split(96):
            pred,z=net(x[b],a[b].long(),h[b])
            loss=F.binary_cross_entropy_with_logits(pred,y[b])
            if kind!='F':
                target=ema.encode(f[b])
                if kind=='C':target=F.layer_norm(target,(32,))
                err=F.smooth_l1_loss(z,target,reduction='none') if kind=='B' else (target-z).square()
                loss=loss+.18*(err.mean(1)*valid[b]).mean()
            if kind in 'DE':
                u=net.encode(x[b,1]);u=u-u.mean(0)
                if kind=='D':loss=loss+.1*F.relu(1-(u.var(0)+1e-4).sqrt()).mean()
                else:
                    cov=u.T@u/(len(b)-1)
                    loss=loss+.01*(cov-t.diag(cov.diag())).square().sum()/32
            opt.zero_grad();loss.backward();opt.step()
            if kind!='F':
                with t.no_grad():
                    for p,q in zip(ema.enc.parameters(),net.enc.parameters()):p.lerp_(q,.03)
    if kind in 'AF':
        tag='JEPA' if kind=='A' else 'MLP'
        old=t.load(f'../lift_gate/gate_{tag}_{seed}.pt',weights_only=True)
        assert all(t.equal(p,old[k]) for k,p in net.state_dict().items())
    t.save(net.state_dict(),f'models/{kind}{seed}.pt')
    print(kind,seed,float(loss.detach()))
