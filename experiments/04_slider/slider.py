"""Experiment 04. One-dimensional sliding, known common initial velocity."""
from pathlib import Path
import numpy as np
import mujoco as mj
import torch as t
from torch import nn
import copy,csv
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
G=9.81
DT=.001
K=20
V=1.8
H=(1,2,4,8,16)
SEEDS=(2701,2702,2703)
OUT=Path(__file__).resolve().parent
def simulate():
    rng=np.random.default_rng(4130)
    patterns=rng.uniform(1,5,(40,16))
    rows=[]
    for mass in [.5,.7,.9,1.2,1.5,2.]:
        for mu in [.1,.2,.3,.4,.5]:
            model=mj.MjModel.from_xml_string(f"""
            <mujoco><option timestep="{DT}" integrator="Euler"/>
            <worldbody><body><joint type="slide" axis="1 0 0" frictionloss="{mass*G*mu}"/>
            <geom type="box" size=".03 .03 .03" mass="{mass}"/></body></worldbody></mujoco>""")
            d=mj.MjData(model)
            for p,forces in enumerate(patterns):
                mj.mj_resetData(model,d)
                d.qvel[0]=V
                x=[0.]
                for F in forces:
                    d.qfrc_applied[0]=F
                    mj.mj_step(model,d,nstep=K)
                    assert d.qvel[0]>0
                    x.append(d.qpos[0])
                rows.append([p,mass,mu,*forces,*x])
    with open(OUT/'trajectories.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['pattern','mass_kg','mu']+[f'force_N_{j}' for j in range(16)]+[f'x_m_{j}' for j in range(17)])
        w.writerows(rows)
    return np.array(rows)

def acceleration(dx):
    vel=np.full(len(dx),V)
    acc=[]
    for s in dx.T:
        a=(s/(DT*K)-vel)/(DT*(K+1)/2)
        acc.append(a)
        vel=vel+K*DT*a
    return np.array(acc).T

class Encoder(nn.Module):
    def __init__(self,gru):
        super().__init__()
        self.gru=gru
        self.core=nn.GRU(3,32,batch_first=True) if gru else nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Linear(96,32))
        self.norm=nn.LayerNorm(32)
    def forward(self,x):
        if self.gru:
            seq=self.core(x)[0]
            j=x[:,:,2].sum(1).long()
            z=seq[t.arange(len(x)),(j-1).clamp_min(0)]*(j>0)[:,None]
        else:z=self.core(x.flatten(1))
        return self.norm(z)

def train(kind,seed,X,A,Y,Z):
    t.manual_seed(seed)
    enc=Encoder(kind=='GRU')
    if kind=='Random':return enc
    latent=kind=='JEPA'
    ema=copy.deepcopy(enc).requires_grad_(False)
    head=nn.Sequential(nn.Linear(33,64),nn.SiLU(),nn.Linear(64,32 if latent else 1))
    opt=t.optim.AdamW([*enc.parameters(),*head.parameters()],lr=.002)
    for epoch in range(20):
        for b in t.randperm(len(X)).split(256):
            z=enc(X[b])
            pred=head(t.cat((z,A[b]),1))
            if latent:
                # The next observation is appended to the context, with the applied action.
                loss=(z+pred-ema(Z[b])).square().mean()+.1*t.relu(1-(z.var(0)+1e-4).sqrt()).mean()
            else:loss=(pred-Y[b]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if latent:
                with t.no_grad():
                    for p,q in zip(ema.parameters(),enc.parameters()):p.lerp_(q,.03)
    return enc.eval()

def ridge(x,train,y):
    x=x.astype(float)
    x=(x-x[train].mean(0))/x[train].std(0).clip(1e-6)
    avg=y[train].mean(0)
    a=x[train]
    return avg+x@np.linalg.solve(a.T@a+.001*len(a)*np.eye(x.shape[1]),a.T@(y[train]-avg))

def main():
    d=simulate()
    F=d[:,3:19];dx=np.diff(d[:,19:],axis=1)
    accel=acceleration(dx)
    err=np.max(abs(accel-(F/d[:,1:2]-G*d[:,2:3])))
    print('maximum acceleration error',err)
    assert err<1e-6
    tr=d[:,0]<32
    y=d[:,1:3]
    assert len(d)==1200 and tr.sum()==960
    records=[]; details=[]
    def report(kind,mode,seed,h,pred):
        test=~tr
        mae=np.abs(pred[test]-y[test]).mean(0)
        records.append([mode,kind,seed,h,*mae])
        for i in np.flatnonzero(test):
            details.append([mode,kind,seed,h,int(i),*y[i],*pred[i]])
    for h in H:
        report('Mean','both',0,h,np.tile(y[tr].mean(0),(len(y),1)))
        if h>=4:
            u=F[:,:h-1];v=accel[:,:h-1]
            slope=((u-u.mean(1,keepdims=True))*v).mean(1)/u.var(1)
            report('Physics','known',0,h,np.c_[1/slope,(slope*u.mean(1)-v.mean(1))/G])
    for known in (True,False):
        mode='known' if known else 'hidden'
        observed=t.Tensor(np.stack([(dx/(DT*K)-V)*2,(F-3)*known,np.ones_like(F)],2))
        seq=[observed*(t.arange(16)<h)[None,:,None] for h in range(17)]
        for h in H:
            report('Raw',mode,0,h,ridge(seq[h-1].flatten(1).numpy(),tr,y))
        X=t.cat([seq[h-1][tr] for h in H])
        Z=t.cat([seq[h][tr] for h in H])
        A=Z.reshape(len(H),-1,16,3)
        action=t.cat([A[i,:,h-1,1:2] for i,h in enumerate(H)])
        target=t.cat([A[i,:,h-1,:1] for i,h in enumerate(H)])
        for seed in SEEDS:
            for kind in ['Random','MLP','JEPA','GRU']:
                enc=train(kind,seed,X,action,target,Z)
                print(mode,seed,kind,flush=True)
                with t.no_grad():
                    for h in H:
                        x=enc(seq[h-1]).numpy()
                        if h==1:assert np.max(np.ptp(x,axis=0))<1e-5
                        report(kind,mode,seed,h,ridge(x,tr,y))
    for name,header,rows in [('metrics','mode model seed frames mass_mae_kg friction_mae',records),('predictions','mode model seed frames trajectory mass_kg mu predicted_mass_kg predicted_mu',details)]:
        with open(OUT/(name+'.csv'),'w') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(header.split());w.writerows(rows)
if __name__=='__main__':main()
