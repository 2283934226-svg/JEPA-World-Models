from collect import *
import time,csv
sys.path.insert(0,'../Fast-JEPA/training')
from fast_world_model import FastWorldModel
import torch as t
t.set_num_threads(2);t.manual_seed(770010)
def dataset(s):
    C=scenes(s);rows=[]
    for suffix,count in [('',6),('-extra',4)]:
        f=Path(s+suffix+'.jsonl')
        while not f.exists() or f.read_bytes().count(b'\n')<len(C)*count:time.sleep(.5)
        rows.extend(map(json.loads,f.read_text().splitlines()))
    rows.sort(key=lambda x:(x['index'],x['plan']))
    z=t.zeros(len(rows),32);u=t.zeros(len(rows),3,24)
    for n,r in enumerate(rows):
        i=C[n//10][0];assert r['plan']==n%10 and r['index']==n//10
        rgb=np.array(rows[n//10*10]['rgb'])
        assert np.allclose(rgb,r['rgb'],atol=1e-7)
        z[n,:4]=t.tensor(np.r_[rgb[:2]/.0055,(rgb[2:]-[.02,.12])/[.036,.025]])
        z[n,4]=1;z[n,10]=(ITEMS[i][2][0]-.026)/.01;z[n,11]=(ITEMS[i][3]-.025)/.01
        p=np.array(r['params'])
        u[n,:,:10]=t.tensor(3*np.tanh(p[:10]));u[n,0,7:10]=0;u[n,:,10:13]=t.eye(3)
        u[n,:,13:21]=t.tensor(np.r_[p[10]/180,p[11]/90,p[12]/30,p[13:16]/.02,p[16],p[17]/35])
        z[n,10]=(r['est']-52)/20
        u[n,:,21:]=t.tensor(p[18:]/[5,1.4,.045])
    return rows,z,u
def score(rows):
    return sum(x['passed'] for x in rows),-sum(x['reason']=='penetration limit' for x in rows),sum(x['reward'] for x in rows)
def choose(rows,plans):return [rows[10*k+j] for k,j in enumerate(plans)]
def predict(s,ep,z,u):
    with t.no_grad():
        f=t.stack([m.eval()(z,u,last_only=True)[:,-1,:3] for m in nets])
        plans=(f[:,:,0].sigmoid()-.45*f[:,:,1].sigmoid()+.25*f[:,:,2]).mean(0).reshape(-1,10).argmax(1).tolist()
    Path('temp.json').write_text(json.dumps([ep,plans]));Path('temp.json').replace(s+'plans.json')
    return plans
tr,z,u=dataset('train')
ck=t.load('../jepa-v6/v6.pt',weights_only=True)
nets=[]
for state in ck['weights']:
    m=FastWorldModel(32,24,1,2,16,64,2,64,2,16,.05,64)
    key='prefix_encoder.token_proj.weight';state[key]=t.nn.functional.pad(state[key],(0,3))
    m.load_state_dict(state);nets.append(m)
opts=[t.optim.AdamW(m.parameters(),lr=.0009,weight_decay=.02) for m in nets]
y=t.tensor([[float(r['passed']),float(r['reason']=='penetration limit'),r['reward']/4] for r in tr])
mid=t.zeros(len(tr),2,9);mask=t.zeros(len(tr),2)
for i,r in enumerate(tr):
    for k,v in enumerate(r['trace']):mid[i,k]=t.tensor(v);mask[i,k]=1
valid=mid[mask.bool()];mu=valid.mean(0);sd=valid.std(0).clamp_min(.001);mid=((mid-mu)/sd).clamp(-4,4)
reward=(y[:,0]-.45*y[:,1]+.25*y[:,2]).view(-1,10)
best=(-1,)
print('V6 loaded | awaiting validation')
va,v,a=dataset('valid')
for ep in range(1,41):
    for m,opt in zip(nets,opts):
        m.train()
        for groups in t.randperm(len(tr)//10).split(10):
            idx=(groups[:,None]*10+t.arange(10)).flatten()
            pred=m(z[idx],u[idx]);f=pred[:,-1,:3]
            world=((pred[:,:2,:9]-mid[idx]).square().mean(-1)*mask[idx]).mean()
            risk=t.nn.functional.binary_cross_entropy_with_logits(f[:,:2],y[idx,:2])+.4*(f[:,2]-y[idx,2]).square().mean()
            S=(f[:,0]-.45*f[:,1]+.25*f[:,2]).view(-1,10)
            w=reward[groups];gap=(w[:,:,None]-w[:,None,:]).relu()
            rank=(gap*t.nn.functional.softplus(S[:,None,:]-S[:,:,None])).sum()/gap.sum().clamp_min(1)
            loss=.3*world+risk+.6*rank
            opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if ep%2==0:
        g=choose(va,predict('valid',ep,v,a));key=score(g)
        print('E',ep,'/40 | valid',key[0],'/36 | overlap',-key[1])
        if key>best:
            best=key;t.save(dict(weights=[m.state_dict() for m in nets],epoch=ep,mu=mu,sd=sd),'v7.pt')
ck=t.load('v7.pt',weights_only=True)
for m,w in zip(nets,ck['weights']):m.load_state_dict(w)
print('Frozen epoch',ck['epoch'],'| testing')
r,z,u=dataset('test')
plans=predict('test',ck['epoch'],z,u)
groups={f'P{j}':r[j::10] for j in range(10)}
groups['V7']=choose(r,plans)
fixed=max(range(10),key=lambda j:score(tr[j::10]))
by_d={d:max(range(10),key=lambda j:score([x for x in tr[j::10] if x['diameter']==d])) for d in [50,56,62,68]}
groups['RGB_table']=choose(r,[by_d[min(by_d,key=lambda d:abs(d-x['est']))] for x in r[::10]])
print('training best',fixed,by_d)
with open('scores.csv','w') as f:
    w=csv.writer(f);w.writerow(['method','all_72','overlap','50mm','56mm','62mm','68mm','35g','75g','125g','mu045','mu08','mu115'])
    for method,g in groups.items():
        row=[method,score(g)[0],-score(g)[1]]+[sum(x['passed'] for x in g if x[key]==v) for key,vals in [('diameter',[50,56,62,68]),('mass',[35,75,125]),('mu',[.45,.8,1.15])] for v in vals]
        w.writerow(row);print(row)
Path('summary.txt').write_text('V7 test: '+str(score(groups['V7'])[0])+'/72   |   best training plan P'+str(fixed)+': '+str(score(groups['P'+str(fixed)])[0])+'/72    |   Q closes viewer')
print('V7 complete | epoch',ck['epoch'])
