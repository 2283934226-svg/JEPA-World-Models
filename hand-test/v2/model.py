import sys,json,time,csv
from pathlib import Path
import torch as t
sys.path.insert(0,'../../Fast-JEPA/training')
from fast_world_model import FastWorldModel
t.set_num_threads(4)
A=json.loads(Path('actions.json').read_text())
K=len(A)
def load(split,n):
    file=Path(split+'.jsonl')
    while not file.exists() or file.read_bytes().count(b'\n')<n*K:time.sleep(2)
    r=list(map(json.loads,file.read_text().splitlines()))
    assert len(r)==n*K
    for j,x in enumerate(r):
        ref=r[j//K*K]
        assert x['id']==j//K and x['a']==A[j%K]
        assert x['xy']==ref['xy'] and x['features']==ref['features']
    return r
def inputs(r):
    # Same pre-grasp RGB-D observation for all candidates. No simulator mass or pose.
    s=t.tensor([x['xy']+x['features'] for x in r])
    a=t.tensor([x['a'] for x in r])
    return s,a
def labels(r):
    y=t.tensor([[float(x['passed']),float(x['reason']=='penetration limit'),min(x['max_overlap_mm'],1),min(x['max_relative_slip_mm']/6,2),x['opposed_ms']/1000,x['supporting_hand_ms']/1000] for x in r])
    obs=t.zeros(len(r),3,9); mask=t.zeros(len(r),3)
    for j,x in enumerate(r):
        for k,v in enumerate(x['trace'][:3]):
            obs[j,k]=t.tensor(v)
            mask[j,k]=1
    return y,obs,mask
def stats(s):
    return s.mean(0),s.std(0).clamp_min(1e-6)
def normalize(s,stat):
    return ((s-stat[0])/stat[1]).clamp(-4,4)
def states(r):
    s,a=inputs(r)
    z=t.nn.functional.pad(normalize(s,ss),(0,23))
    cmd=normalize(a,sa)[:,None,:].expand(-1,4,-1).clone()
    cmd[:,:2,4:]=0
    cmd[:,2,5:]=0
    return z,t.cat((cmd,t.eye(4).expand(len(r),-1,-1)),2)
def network():
    return FastWorldModel(32,11,1,2,16,64,2,64,2,16,.05,64)
@t.no_grad()
def scores(nets,st):
    p=t.stack([m.eval()(*st,last_only=True)[:,-1,:2].sigmoid() for m in nets]).mean(0)
    return (p[:,0]-.5*p[:,1]).view(-1,K)
def evaluate(r,picks):
    rows=[r[i*K+j] for i,j in enumerate(picks)]
    return [sum(x['passed'] for x in rows),sum(x['reason']=='penetration limit' for x in rows)]
if __name__=="__main__":
    train=load('train',96)
    ss,sa=map(stats,inputs(train))
    z,a=states(train)
    y,obs,mask=labels(train)
    so=stats(obs[mask.bool()])
    obs=normalize(obs,so)
    best=int(y[:,0].view(-1,K).sum(0).argmax())
    print('训练集各动作成功数',y[:,0].view(-1,K).sum(0).tolist(),'固定方案',best)
    valid=load('valid',24)
    v=states(valid)
    t.manual_seed(627)
    nets=[network() for _ in range(3)]
    opts=[t.optim.AdamW(m.parameters(),lr=.002,weight_decay=.03) for m in nets]
    bestval=(-1,-100)
    for epoch in range(40):
        for m,opt in zip(nets,opts):
            m.train()
            for ids in t.randperm(len(train)).split(96):
                p=m(z[ids],a[ids])
                mid=((p[:,:3,:9]-obs[ids]).square().mean(2)*mask[ids]).mean()
                f=p[:,3,:6]
                loss=.25*mid+t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[ids,:2])+.25*(f[:,2:]-y[ids,2:]).square().mean()
                opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (epoch+1)%5==0:
            sc=scores(nets,v)
            ok,over=evaluate(valid,sc.argmax(1).tolist())
            print('Fast-JEPA epoch',epoch+1,'验证通过',ok,'/24 超限',over)
            if (ok,-over)>bestval:
                bestval=(ok,-over)
                t.save(dict(weights=[m.state_dict() for m in nets],stats=[ss,sa,so],actions=A,epoch=epoch+1),'ensemble.pt')
    ck=t.load('ensemble.pt',weights_only=True)
    for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
    print('冻结模型 epoch',ck['epoch'],'等待独立测试')
    test=load('test',48)
    sc=scores(nets,states(test))
    pick=sc.argmax(1).tolist()
    chosen=[test[i*K+j] for i,j in enumerate(pick)]
    with open('results.csv','w') as f:
        w=csv.writer(f);w.writerow(['scene','g','action','score','selected','passed','reason','max_overlap_mm','slip_mm','collision'])
        for i,x in enumerate(test):
            q,j=divmod(i,K)
            w.writerow([q,x['mass_g'],j,float(sc[q,j]),int(j==pick[q]),int(x['passed']),x['reason'],x['max_overlap_mm'],x['max_relative_slip_mm'],x['collision']])
    for name,p in [('原控制器',[0]*48),('训练集最佳固定方案',[best]*48),('Fast-JEPA',pick)]:
        print(name,'[通过数, 超限数] /48',evaluate(test,p))
    print('存在成功候选的场景数',sum(any(x['passed'] for x in test[j:j+K]) for j in range(0,len(test),K)))
    Path('chosen.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in chosen))
