from simulate import *
from fit import model,t,inputs,vector
import csv
def read(name,n):
    f=Path(name+'.jsonl')
    while not f.exists() or f.read_bytes().count(b'\n')<n:time.sleep(1)
    rows=list(map(json.loads,f.read_text().splitlines()))
    assert len(rows)==n
    return rows
def dataset(name):
    C=scenes(name)
    r=read(name,len(C)*6)
    for i,row in enumerate(r):
        assert row['plan']==i%6 and row['index']==1+i//6
        assert row['rgb_mm']==r[i//6*6]['rgb_mm']
        assert row['shape']==tc.LABELS[C[i//6][0]]
    state=[vector(c,r[i*6]['rgb_mm']) for i,c in enumerate(C) for _ in range(6)]
    acts=np.vstack([L[category(c[0])] for c in C])
    z,u=inputs(state,acts)
    u[:,:,:10]*=3
    return r,z,u
def targets(r):
    y=t.tensor([[float(x['passed']),float(x['reason']=='penetration limit'),x['reward']/4] for x in r])
    mid=t.zeros(len(r),2,9);mask=t.zeros(len(r),2)
    for i,x in enumerate(r):
        for k,v in enumerate(x['trace']):
            mid[i,k]=t.tensor(v);mask[i,k]=1
    valid=mid[mask.bool()]
    mu,sd=valid.mean(0),valid.std(0).clamp_min(.001)
    return y,((mid-mu)/sd).clamp(-4,4),mask,mu,sd
@t.no_grad()
def predict(nets,z,u):
    p=t.stack([m.eval()(z,u,last_only=True)[:,-1,:3] for m in nets])
    score=p[:,:,0].sigmoid()-.45*p[:,:,1].sigmoid()+.25*p[:,:,2]
    return score.mean(0).reshape(-1,6)
def pick(r,j):return [r[6*i+h] for i,h in enumerate(j)]
def metrics(rows):return [sum(x['passed'] for x in rows),sum(x['reason']=='penetration limit' for x in rows)]
def fit():
    tr,z,u=dataset('train')
    va,v,a=dataset('valid')
    y,mid,mask,mu,sd=targets(tr)
    reward=(y[:,0]-.45*y[:,1]+.25*y[:,2]).view(-1,6)
    fixed=reward.view(-1,6,6).mean(0).argmax(1)
    t.manual_seed(17342)
    nets=[model() for _ in range(3)]
    opts=[t.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.02) for m in nets]
    best=(-1,-100,-100.)
    for ep in range(60):
        for m,opt in zip(nets,opts):
            m.train()
            for groups in t.randperm(72).split(12):
                idx=(groups[:,None]*6+t.arange(6)).flatten()
                pred=m(z[idx],u[idx])
                f=pred[:,-1,:3]
                world=((pred[:,:2,:9]-mid[idx]).square().mean(-1)*mask[idx]).mean()
                risk=t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[idx,:2])+.4*(f[:,2]-y[idx,2]).square().mean()
                s=(f[:,0]-.45*f[:,1]+.25*f[:,2]).view(-1,6)
                w=reward[groups]
                gap=(w[:,:,None]-w[:,None,:]).relu()
                rank=(gap*t.nn.functional.softplus(s[:,None,:]-s[:,:,None])).sum()/gap.sum().clamp_min(1)
                loss=risk+.6*rank
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (ep+1)%5==0:
            rows=pick(va,predict(nets,v,a).argmax(1).tolist())
            ok,over=metrics(rows)
            key=ok,-over,sum(r['reward'] for r in rows)
            print('epoch',ep+1,'validation',ok,'/24 overlap',over)
            if key>best:
                best=key
                t.save(dict(weights=[m.state_dict() for m in nets],epoch=ep+1,fixed=fixed,mu=mu,sd=sd),'terminal.pt')
    print('Frozen',t.load('terminal.pt',weights_only=True)['epoch'])
if __name__=='__main__':fit()
