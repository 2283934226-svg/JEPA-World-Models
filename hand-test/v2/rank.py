import model as m
from model import *
train=load('train',96);valid=load('valid',24)
m.ss,m.sa=map(stats,inputs(train))
z,a=states(train)
y,obs,mask=labels(train)
so=stats(obs[mask.bool()])
obs=normalize(obs,so)
v=states(valid)
t.manual_seed(689)
nets=[network() for _ in range(3)]
opts=[t.optim.AdamW(net.parameters(),lr=.001) for net in nets]
best=(-1,-100)
for epoch in range(55):
    for net,opt in zip(nets,opts):
        net.train()
        for groups in t.randperm(96).split(24):
            ix=(groups[:,None]*K+t.arange(K)).flatten()
            p=net(z[ix],a[ix])
            mid=((p[:,:3,:9]-obs[ix]).square().mean(2)*mask[ix]).mean()
            f=p[:,3,:6]
            success=y[ix,0].view(-1,K)
            risk=y[ix,1].view(-1,K)
            utility=success-.25*risk
            # Train on matched, informative pairs, weighting all five choices per scene.
            diff=utility[:,:,None]-utility[:,None,:]
            score=(f[:,0]-.5*f[:,1]).view(-1,K)
            gaps=score[:,:,None]-score[:,None,:]
            rank=(t.nn.functional.softplus(-gaps)*diff.clamp_min(0)).sum()/diff.clamp_min(0).sum().clamp_min(1)
            loss=rank+.15*mid+.4*t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[ix,:2])+.15*(f[:,2:]-y[ix,2:]).square().mean()
            opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    if (epoch+1)%5==0:
        pick=scores(nets,v).argmax(1)
        ok,over=evaluate(valid,pick.tolist())
        print('配对排序 epoch',epoch+1,'验证通过',ok,'超限',over,'各动作次数',pick.bincount(minlength=K).tolist())
        if (ok,-over)>best:
            best=(ok,-over)
            t.save(dict(weights=[net.state_dict() for net in nets],stats=[m.ss,m.sa,so],actions=A,epoch=epoch+1),'ranked.pt')
