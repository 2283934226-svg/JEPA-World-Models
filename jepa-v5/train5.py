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
    for i,(k,_,_) in enumerate(C):
        w,h=(.026,.025) if k==0 else (tc.OBJECTS[k-1][2][0],tc.OBJECTS[k-1][3])
        z[i*6:i*6+6,10]=(w-.026)/.01
        z[i*6:i*6+6,11]=(h-.025)/.01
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
    print('Collecting 1152 training trials')
    tr,z,u=dataset('train')
    print('Collecting 288 validation trials')
    va,v,a=dataset('valid')
    y,mid,mask,mu,sd=targets(tr)
    reward=(y[:,0]-.45*y[:,1]+.25*y[:,2]).view(-1,6)
    fixed=reward.view(-1,8,6).mean(0).argmax(1)
    t.manual_seed(17342)
    nets=[model() for _ in range(3)]
    for net,weights in zip(nets,t.load('../jepa-v4/v4.pt',weights_only=True)['weights']):net.load_state_dict(weights)
    print('V4 loaded | fine-tuning 3 models')
    opts=[t.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.02) for m in nets]
    best=(-1,-100,-100.)
    for ep in range(60):
        for m,opt in zip(nets,opts):
            m.train()
            for groups in t.randperm(192).split(12):
                idx=(groups[:,None]*6+t.arange(6)).flatten()
                pred=m(z[idx],u[idx])
                f=pred[:,-1,:3]
                world=((pred[:,:2,:9]-mid[idx]).square().mean(-1)*mask[idx]).mean()
                risk=t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[idx,:2])+.4*(f[:,2]-y[idx,2]).square().mean()
                s=(f[:,0]-.45*f[:,1]+.25*f[:,2]).view(-1,6)
                w=reward[groups]
                gap=(w[:,:,None]-w[:,None,:]).relu()
                rank=(gap*t.nn.functional.softplus(s[:,None,:]-s[:,:,None])).sum()/gap.sum().clamp_min(1)
                loss=.3*world+risk+.6*rank
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (ep+1)%5==0:
            plans=predict(nets,v,a).argmax(1).tolist()
            Path('val.tmp').write_text(json.dumps([ep+1,plans]))
            Path('val.tmp').replace('valplans.json')
            rows=pick(va,plans)
            ok,over=metrics(rows)
            key=ok,-over,sum(r['reward'] for r in rows)
            print('epoch',ep+1,'validation',ok,'/48 overlap',over)
            if key>best:
                best=key
                t.save(dict(weights=[m.state_dict() for m in nets],epoch=ep+1,fixed=fixed,mu=mu,sd=sd),'v5.pt')
    print('Frozen',t.load('v5.pt',weights_only=True)['epoch'])
    ck=t.load('v5.pt',weights_only=True)
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    print('Frozen epoch',ck['epoch'],'| awaiting test trials')
    r,z,u=dataset('fresh')
    plans=predict(nets,z,u).argmax(1).tolist()
    Path('test.tmp').write_text(json.dumps(plans))
    Path('test.tmp').replace('testplans.json')
    z[:,10:]=0
    for m,w in zip(nets,t.load('../jepa-v4/v4.pt',weights_only=True)['weights']):m.load_state_dict(w)
    groups={'V5':pick(r,plans),'V4':pick(r,predict(nets,z,u).argmax(1).tolist()),'fixed':pick(r,fixed.tolist()*15),'expert':r[::6]}
    with open('scores.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','pass','overlap',*tc.LABELS[:8]])
        for name,g in groups.items():
            row=[name,*metrics(g),*[metrics(g[i::8])[0] for i in range(8)]]
            writer.writerow(row);print(row)
    Path('selected.json').write_text(json.dumps(groups))
    Path('results.txt').write_text('Test /120   '+ '    '.join(name+': '+str(metrics(g)[0]) for name,g in groups.items())+'   |   V5 wide: '+str(metrics(groups['V5'][6::8])[0])+'/15')
    print('Test complete')
if __name__=='__main__':fit()
