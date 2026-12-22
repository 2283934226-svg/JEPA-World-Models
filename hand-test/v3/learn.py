import sys,json,csv,time
from pathlib import Path
import torch as t
from torch import nn
sys.path.insert(0,'../../Fast-JEPA/training')
from fast_world_model import FastWorldModel
t.set_num_threads(4)
A=json.loads(Path('actions.json').read_text());K=len(A)
def read(name,n):
    fn=Path(name+'.jsonl')
    while not fn.exists() or fn.read_bytes().count(b'\n')<K*n:time.sleep(1)
    r=[json.loads(l) for l in fn.read_text().splitlines()]
    assert len(r)==K*n
    for j,x in enumerate(r):
        assert x['id']==j//K and x['a']==A[j%K]
        b=r[j//K*K]
        if x['sense'] is not None and b['sense'] is not None:
            assert max(abs(i-k) for i,k in zip(x['sense'],b['sense']))<1e-5
    return r
def inputs(sense,goal):
    s=t.tensor([v if v else [0.]*19 for v in sense],dtype=t.float32)
    s[:,:2]-=t.tensor(goal)
    return s
def stats(x):return x.mean(0),x.std(0).clamp_min(.0001)
def norm(x,ms):return ((x-ms[0])/ms[1]).clamp(-4,4)
def states(rows):
    return inputs([r['sense'] for r in rows[::K]],[r['xy'][2:] for r in rows[::K]])
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w=FastWorldModel(32,11,1,2,16,64,2,64,2,16,.05,64)
        self.actor=nn.Sequential(nn.Linear(32+19+6,48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,1))
    def forward(self,x,ms):
        x=norm(x,ms).repeat_interleave(K,0)
        z=nn.functional.pad(x,(0,13))
        act=t.tensor(A)[:,4:].float()
        act=norm(act,stats(act)).repeat(len(x)//K,1)
        u=act[:,None].expand(-1,3,-1).clone()
        u[:,0,[1,2,5]]=0
        cmd=t.cat((u,t.eye(5)[:3].expand(len(x),-1,-1)),2)
        p=self.w(z,cmd)
        f=p[:,-1]
        logits=self.actor(t.cat((x,f,act),1)).flatten()+f[:,0]-.6*f[:,1]
        return logits.view(-1,K),p
def labels(r):
    obs=t.zeros(len(r),2,9);mask=t.zeros(len(r),2)
    for j,row in enumerate(r):
        for k,v in enumerate(row['trace'][3:5]):
            obs[j,k]=t.tensor(v);mask[j,k]=1
    y=t.tensor([[float(x['passed']),float(x['reason']=='penetration limit'),min(x['max_overlap_mm'],1.),min(x['max_relative_slip_mm']/6,2.)] for x in r])
    rew=2*y[:,0]-y[:,1]-.15*y[:,2]-.1*y[:,3]-.08*y[:,0]*t.tensor([(x['elapsed']-5000)/1000 for x in r])
    return y,norm(obs,stats(obs[mask.bool()])),mask,rew.view(-1,K)
@t.no_grad()
def choose(models,x,ms):
    return t.stack([m.eval()(x,ms)[0] for m in models]).mean(0)
def metrics(r):
    return [sum(x['passed'] for x in r),sum(x['reason']=='penetration limit' for x in r)]
def select(r,s):
    return [r[i*K+j] for i,j in enumerate(s.argmax(1).tolist())]
def restore():
    c=t.load('policy.pt',weights_only=True)
    nets=[Policy() for _ in c['w']]
    for m,w in zip(nets,c['w']):m.load_state_dict(w)
    return nets,c['ms']
if __name__=='__main__':
    tr=read('train',105);va=read('valid',24)
    x=states(tr);v=states(va);ms=stats(x)
    y,obs,mask,R=labels(tr)
    print('各候选训练通过',y[:,0].view(-1,K).sum(0).tolist(),'验证基线',metrics(va[::K]))
    t.manual_seed(3729)
    models=[Policy() for _ in range(3)]
    opts=[t.optim.AdamW(m.parameters(),lr=.0016,weight_decay=.025) for m in models]
    best=(-1,-100)
    for epoch in range(50):
        for m,opt in zip(models,opts):
            m.train()
            for ids in t.randperm(len(x)).split(21):
                q=(ids[:,None]*K+t.arange(K)).flatten()
                logits,p=m(x[ids],ms)
                mid=((p[:,:2,:9]-obs[q]).square().mean(-1)*mask[q]).mean()
                risk=nn.functional.binary_cross_entropy_with_logits(p[:,-1,:2],y[q,:2])+.2*(p[:,-1,2:4]-y[q,2:]).square().mean()
                prob=logits.softmax(1)
                # Full-information contextual bandit: exact expected reward over five simulated options.
                objective=(prob*(R[ids]-.18*logits.log_softmax(1))).sum(1).mean()
                loss=.35*mid+risk-.55*objective
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (epoch+1)%5==0:
            s=choose(models,v,ms)
            ok,over=metrics(select(va,s))
            print('Fast-JEPA + bandit epoch',epoch+1,'验证通过',ok,'/24 超限',over)
            if (ok,-over)>best:
                best=(ok,-over)
                t.save(dict(epoch=epoch+1,w=[m.state_dict() for m in models],ms=ms,actions=A),'policy.pt')
    nets,ms=restore()
    print('冻结轮次',t.load('policy.pt',weights_only=True)['epoch'])
    te=read('test',60)
    s=choose(nets,states(te),ms)
    chosen=select(te,s)
    print('60 个新场景 [通过,超限] 原版',metrics(te[::K]),'第三轮',metrics(chosen),'各动作次数',s.argmax(1).bincount(minlength=K).tolist())
    with open('results.csv','w') as f:
        w=csv.writer(f);w.writerow(['scene','mass_g','plan','score','chosen','passed','reason','elapsed_ms','overlap_mm','slip_mm','collision'])
        for j,r in enumerate(te):
            i,k=divmod(j,K)
            w.writerow([i,r['mass_g'],k,float(s[i,k]),int(k==s[i].argmax()),int(r['passed']),r['reason'],r['elapsed'],r['max_overlap_mm'],r['max_relative_slip_mm'],r['collision']])
    Path('chosen.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chosen))
