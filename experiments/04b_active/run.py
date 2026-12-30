import json, csv, copy, math
from pathlib import Path
import mujoco as mj
import numpy as np
import torch as t
from torch import nn
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
out=Path(__file__).resolve().parent
live=[]
def status(msg):
    print(msg,flush=True)
    p=out/'progress.tmp'
    p.write_text(json.dumps(dict(msg=msg,rows=live)))
    p.replace(out/'progress.json')

def trial(m,mu,f0,forces):
    model=mj.MjModel.from_xml_string(f'<mujoco><option timestep=".001" integrator="Euler"/><worldbody><body><joint type="slide" axis="1 0 0" frictionloss="{m*mu*9.81}"/><geom type="box" size=".03 .03 .03" mass="{m}"/></body></worldbody></mujoco>')
    d=mj.MjData(model);d.qvel[0]=1.8;d.qfrc_applied[0]=f0
    x=[0.]
    def step():
        mj.mj_step(model,d)
        assert d.qvel[0]>0
        return float(d.qpos[0])
    x.extend(step() for _ in range(160))
    state=mj.mjtState.mjSTATE_INTEGRATION
    buf=np.zeros(mj.mj_stateSize(model,state))
    mj.mj_getState(model,d,buf,state)
    tracks=[]
    for f in forces:
        mj.mj_setState(model,d,buf,state)
        d.qfrc_applied[0]=f
        tracks.append(x+[step() for _ in range(160)])
    return np.array(tracks)

def generate():
    rng=np.random.default_rng(42003)
    groups=[(1.2,.2,2.,.1,2.943)]
    while len(groups)<721:
        a,b=sorted(rng.uniform(.5,2.,2))
        f=rng.uniform(1.5,4.5);mu=rng.uniform(.1,.5)
        other=mu+f*(1/b-1/a)/9.81
        if b-a>.15 and .1<other<.5:groups.append((a,mu,b,other,f))
    features=[];paths=[];candidates=[]
    for i,(a,u,b,v,f) in enumerate(groups):
        if i%80==0:status(f'MuJoCo   |   matched pairs {i} / 721   |   restoring state before each force')
        fs=np.r_[np.arange(1.,5.1,.5),f]
        A=trial(a,u,f,fs);B=trial(b,v,f,fs)
        assert np.max(abs(A[:,:161]-B[:,:161]))<1e-11
        assert np.max(abs((A[:,-1]-B[:,-1])-(fs-f)*(1/a-1/b)*.01288))<1e-10
        features.append(np.stack([(np.diff(A[0,:161:20])/.02-1.8)*3,np.full(8,f-3)],1))
        paths.append(1000*np.stack([A-A[-1],B-B[-1]],1))
        candidates.append(fs)
    np.savez_compressed(out/'pairs.npz',history=features,parameters=groups,force=candidates,offsets_mm=np.array(paths)[:,:,:,::20])
    return np.array(features),np.array(candidates),np.array(paths)

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.gru=kind=='GRU'
        self.enc=nn.GRU(2,32,batch_first=True) if self.gru else nn.Sequential(nn.Flatten(),nn.Linear(16,96),nn.SiLU(),nn.Linear(96,32))
        self.norm=nn.LayerNorm(32)
        self.dyn=nn.Sequential(nn.Linear(33,64),nn.SiLU(),nn.Linear(64,32))
        self.head=nn.Linear(32,2)
    def encode(self,x):
        z=self.enc(x)
        return self.norm(z[0][:,-1] if self.gru else z)
    def forward(self,x,a):
        z=self.encode(x)
        h=self.dyn(t.cat([z,a],1))
        return self.head(h),h

def fit(kind,s,X,F,P):
    t.manual_seed(s)
    net=Net(kind)
    ema=copy.deepcopy(net).requires_grad_(False)
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    x=t.Tensor(X[1:601]).repeat_interleave(10,0)
    a=t.Tensor(F[1:601].reshape(-1,1)-3)
    future=t.Tensor(P[1:601,:,:,180::20].transpose(0,1,3,2).reshape(-1,8,2)/20.)
    for ep in range(36):
        if ep%6==0:status(f'Training    {kind}    |    seed {s}    |    epoch {ep+1} / 36')
        for idx in t.randperm(len(x)).split(256):
            y,h=net(x[idx],a[idx])
            loss=(y-future[idx,-1]).square().mean()
            if kind=='JEPA':
                # Target encodes one future per possible world with its force channel.
                offsets=future[idx].transpose(1,2).reshape(-1,8)
                speed=t.diff(offsets,dim=1,prepend=t.zeros(len(offsets),1))*3
                force=a[idx].repeat_interleave(2,0).expand(-1,8)
                target=ema.encode(t.stack((speed,force),2)).reshape(-1,2,32).mean(1)
                loss=loss+.1*(h-target).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if kind=='JEPA':
                with t.no_grad():
                    for p,q in zip(ema.parameters(),net.parameters()):p.lerp_(q,.03)
    with t.no_grad():
        y,_=net(t.Tensor(X).repeat_interleave(10,0),t.Tensor(F.reshape(-1,1)-3))
        return y.numpy().reshape(-1,10,2)*20

def write(name,data):
    with open(out/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)

def evaluate():
    X,F,P=generate()
    results=[];predictions=[];scores=[]
    test=[0,*range(601,721)]
    def assess(model,s,choice,sign):
        allrows=[]
        for i in test:
            j=choice[i]
            diff=P[i,:,0,-1]-P[i,:,1,-1]
            gap=abs(diff[j]);best=max(abs(diff))
            # independent Gaussian endpoint error per slider, SD 2 mm
            acc=.5*(1+math.erf(sign[i,j]*diff[j]/4))
            row=dict(pair=i,model=model,seed=s,force_N=F[i,j],gap_mm=gap,oracle_mm=best,regret_mm=best-gap,optimal=int(best-gap<1e-8),expected_order_acc=acc)
            results.append(row)
            if i:allrows.append(row)
        scores.append(dict(model=model,seed=s,**{k:np.mean([r[k] for r in allrows]) for k in ('gap_mm','regret_mm','optimal','expected_order_acc')}))
    for s in [2701,2702,2703]:
        for model in ['JEPA','MLP','GRU']:
            pred=fit(model,s,X,F,P)
            diff=pred[:,:,0]-pred[:,:,1]
            choice=np.abs(diff).argmax(1)
            assess(model,s,choice,np.sign(diff))
            for i in test:
                for j in range(10):
                    predictions.append(dict(pair=i,model=model,seed=s,force_N=F[i,j],pred_signed_mm=diff[i,j],true_signed_mm=P[i,j,0,-1]-P[i,j,1,-1],chosen=int(j==choice[i])))
            j=choice[0];a,b=P[0,j]
            live.append(dict(model=model,seed=s,force=F[0,j],gap=abs(a[-1]-b[-1]),a=a.tolist(),b=b.tolist()))
            status(f'Completed {len(live)} / 9    |    matched history verified')
    direction=np.sign(F-F[:,[-1]])
    for name,choice in [('unchanged',np.full(len(F),9)),('fixed5',np.full(len(F),8)),('farthest',abs(F-F[:,[-1]]).argmax(1))]:
        assess(name,0,choice,direction)
    write('decisions.csv',results);write('scores.csv',scores);write('predictions.csv',predictions)
    status('Completed 9 / 9    |    MuJoCo replay    |    shared history to 160 ms')
if __name__=='__main__':evaluate()
