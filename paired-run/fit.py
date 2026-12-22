from pure import *
sys.path.insert(0,'../Fast-JEPA/training')
from fast_world_model import FastWorldModel
import torch as t
t.set_num_threads(2)
def vector(c,rgb):
    i,spawn,_=c
    feat=np.eye(6)[i if i<6 else tc.OBJECTS[i-1][4]]
    return np.r_[spawn/tc.PICK,(np.array(rgb)/1000-tc.TARGET)/tc.SPAN,feat]
def inputs(X,a):
    z=t.nn.functional.pad(t.tensor(np.array(X),dtype=t.float32),(0,22))
    u=t.tensor(np.array(a),dtype=t.float32)[:,None,:].expand(-1,3,-1).clone()
    u[:,0,7:]=0
    return z,t.cat((u,t.eye(3).expand(len(z),3,3)),2)
def model():return FastWorldModel(32,13,1,2,16,64,2,64,2,16,.05,64)
@t.no_grad()
def select(net,C,rgb):
    X=[vector(c,o) for c,o in zip(C,rgb) for _ in options]
    p=net.eval()(*inputs(X,np.tile(options,(len(C),1))),last_only=True)[:,-1]
    scores=p[:,0].sigmoid()-.5*p[:,1].sigmoid()+.35*p[:,2]
    return scores.view(len(C),-1).argmax(1).tolist()
if __name__=='__main__':
    while not Path('observations.json').exists():time.sleep(1)
    R=list(map(json.loads,open('pure_train.jsonl')))
    assert len(R)==216
    rgb=json.load(open('observations.json'))
    X=[vector(c,r['rgb_mm']) for c,r in zip(training,R)]
    z,u=inputs(X,[options[r['plan']] for r in R])
    obs=t.zeros(len(R),2,9);mask=t.zeros(len(R),2)
    for j,r in enumerate(R):
        for k,tr in enumerate(r['trace']):
            obs[j,k]=t.tensor(tr);mask[j,k]=1
    valid=obs[mask.bool()]
    mu=valid.mean(0);sd=valid.std(0).clamp_min(.001)
    obs=((obs-mu)/sd).clamp(-4,4)
    y=t.tensor([[float(r['passed']),float(r['reason']=='penetration limit'),r['reward']/4] for r in R])
    print('独立训练通过',int(y[:,0].sum()),'/216')
    t.manual_seed(3131)
    net=model()
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    best=(-1,-999)
    with mp.get_context('spawn').Pool(7,initializer=init) as p,open('validation.jsonl','w') as log:
        for epoch in range(45):
            net.train()
            for ix in t.randperm(216).split(54):
                v=net(z[ix],u[ix])
                mid=((v[:,:2,:9]-obs[ix]).square().mean(2)*mask[ix]).mean()
                f=v[:,2,:3]
                loss=.25*mid+t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[ix,:2])+(f[:,2]-y[ix,2]).square().mean()
                opt.zero_grad();loss.backward();opt.step()
            if (epoch+1)%5==0:
                plans=select(net,val,rgb[:12])
                results=p.map(run,[(c,j,i) for i,(c,j) in enumerate(zip(val,plans))])
                score=sum(x['passed'] for x in results),np.mean([x['reward'] for x in results])
                print('Fast-JEPA epoch',epoch+1,'验证通过',score[0],'/12')
                print(json.dumps(dict(epoch=epoch+1,results=results)),file=log,flush=True)
                if score>best:
                    best=score;t.save(dict(net=net.state_dict(),epoch=epoch+1,mu=mu,sd=sd),'pure.pt')
        ck=t.load('pure.pt',weights_only=True);net.load_state_dict(ck['net'])
        print('冻结轮次',ck['epoch'])
        plans=select(net,tests,rgb[12:])
        batch(p,'pure_test',tests,plans)
        print('独立 Fast-JEPA 通过',sum(x['passed'] for x in map(json.loads,open('pure_test.jsonl'))),'/40')
