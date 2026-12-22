from collect import *
import time,csv
sys.path.insert(0,'../Fast-JEPA/training')
from fast_world_model import FastWorldModel
import torch as t
t.set_num_threads(2);t.manual_seed(760010)
def dataset(s):
    C=scenes(s);f=Path(s+'.jsonl')
    while not f.exists() or f.read_bytes().count(b'\n')<len(C)*6:time.sleep(.5)
    rows=list(map(json.loads,f.read_text().splitlines()))
    z=t.zeros(len(rows),32);u=t.zeros(len(rows),3,21)
    for n,r in enumerate(rows):
        i=C[n//6][0];assert r['plan']==n%6 and r['index']==n//6
        rgb=np.array(rows[n//6*6]['rgb'])
        assert np.allclose(rgb,r['rgb'],atol=1e-7)
        z[n,:4]=t.tensor(np.r_[rgb[:2]/.0055,(rgb[2:]-[.02,.12])/[.036,.025]])
        z[n,4]=1;z[n,10]=(ITEMS[i][2][0]-.026)/.01;z[n,11]=(ITEMS[i][3]-.025)/.01
        p=np.array(r['params'])
        u[n,:,:10]=t.tensor(3*np.tanh(p[:10]));u[n,0,7:10]=0;u[n,:,10:13]=t.eye(3)
        u[n,:,13:]=t.tensor(np.r_[p[10]/180,p[11]/90,p[12]/30,p[13:16]/.02,p[16],p[17]/35])
    return rows,z,u
def score(rows):
    return sum(x['passed'] for x in rows),-sum(x['reason']=='penetration limit' for x in rows),sum(x['reward'] for x in rows)
def choose(rows,plans):return [rows[6*k+j] for k,j in enumerate(plans)]
def predict(s,ep,z,u):
    with t.no_grad():
        f=t.stack([m.eval()(z,u,last_only=True)[:,-1,:3] for m in nets])
        plans=(f[:,:,0].sigmoid()-.45*f[:,:,1].sigmoid()+.25*f[:,:,2]).mean(0).reshape(-1,6).argmax(1).tolist()
    Path('temp.json').write_text(json.dumps([ep,plans]));Path('temp.json').replace(s+'plans.json')
    return plans
tr,z,u=dataset('train')
ck=t.load('../jepa-v5/v5.pt',weights_only=True)
nets=[]
for state in ck['weights']:
    m=FastWorldModel(32,21,1,2,16,64,2,64,2,16,.05,64)
    key='prefix_encoder.token_proj.weight';state[key]=t.nn.functional.pad(state[key],(0,8))
    m.load_state_dict(state);nets.append(m)
opts=[t.optim.AdamW(m.parameters(),lr=.0009,weight_decay=.02) for m in nets]
y=t.tensor([[float(r['passed']),float(r['reason']=='penetration limit'),r['reward']/4] for r in tr])
mid=t.zeros(len(tr),2,9);mask=t.zeros(len(tr),2)
for i,r in enumerate(tr):
    for k,v in enumerate(r['trace']):mid[i,k]=t.tensor(v);mask[i,k]=1
valid=mid[mask.bool()];mu=valid.mean(0);sd=valid.std(0).clamp_min(.001);mid=((mid-mu)/sd).clamp(-4,4)
reward=(y[:,0]-.45*y[:,1]+.25*y[:,2]).view(-1,6)
best=(-1,)
print('V5 weights loaded | new wrist features')
va,v,a=dataset('valid')
for ep in range(1,41):
    for m,opt in zip(nets,opts):
        m.train()
        for groups in t.randperm(len(tr)//6).split(10):
            idx=(groups[:,None]*6+t.arange(6)).flatten()
            pred=m(z[idx],u[idx]);f=pred[:,-1,:3]
            world=((pred[:,:2,:9]-mid[idx]).square().mean(-1)*mask[idx]).mean()
            risk=t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[idx,:2])+.4*(f[:,2]-y[idx,2]).square().mean()
            S=(f[:,0]-.45*f[:,1]+.25*f[:,2]).view(-1,6)
            w=reward[groups];gap=(w[:,:,None]-w[:,None,:]).relu()
            rank=(gap*t.nn.functional.softplus(S[:,None,:]-S[:,:,None])).sum()/gap.sum().clamp_min(1)
            loss=.3*world+risk+.6*rank
            opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if ep%2==0:
        g=choose(va,predict('valid',ep,v,a));key=score(g)
        print('E',ep,'/40 | valid',key[0],'/20 | overlap',-key[1])
        if key>best:
            best=key;t.save(dict(weights=[m.state_dict() for m in nets],epoch=ep,mu=mu,sd=sd),'v6.pt')
ck=t.load('v6.pt',weights_only=True)
for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
print('Frozen epoch',ck['epoch'],'| testing')
r,z,u=dataset('test')
plans=predict('test',ck['epoch'],z,u)
groups={f'P{j}':r[j::6] for j in range(6)}
groups['V6']=choose(r,plans)
with open('scores.csv','w') as f:
    w=csv.writer(f);w.writerow(['method','all_50','overlap_50','wide_30','wide_overlap','cylinder_10','medium_10'])
    for method,g in groups.items():
        wide=[x for x in g if x['shape']=='wide_cylinder']
        row=[method,score(g)[0],-score(g)[1],score(wide)[0],-score(wide)[1],score(g[1::5])[0],score(g[3::5])[0]]
        w.writerow(row);print(row)
Path('summary.txt').write_text('Wide /30    '+'   '.join(k+' '+str(score([x for x in g if x['shape']=='wide_cylinder'])[0]) for k,g in groups.items()))
print('V6 test complete | best epoch',ck['epoch'])
