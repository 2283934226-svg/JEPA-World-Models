import numpy as np
import mujoco as mj
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def update(msg):
    print(msg,flush=True)
    p=root/'progress.tmp'
    p.write_text(json.dumps(dict(msg=msg,rows=[])))
    p.replace(root/'progress.json')

def simulate(m,u,fs,limit=True):
    f=fs[-1]
    model=mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" integrator="Euler"/>
    <worldbody><body><joint type="slide" axis="1 0 0" limited="{'true' if limit else 'false'}"
    range="-1 .118" solreflimit=".004 1" damping="{1.5*m}" stiffness="{20*m}"
    frictionloss="{m*u*9.81}" solreffriction=".002 1"/>
    <geom type="box" size=".01 .01 .01" mass="{m}"/></body></worldbody></mujoco>""")
    d=mj.MjData(model)
    d.qvel[0]=.6
    base=m*u*9.81
    def step(force):
        model.dof_frictionloss[0]=base*(1+.3*max(0,1-abs(d.qvel[0])/.02))
        d.qfrc_applied[0]=force
        mj.mj_step(model,d)
        return d.qpos[0]*1000
    history=[0]+[step(f) for _ in range(160)]
    assert d.qvel[0]>.02 and history[-1]<118
    state=mj.mjtState.mjSTATE_INTEGRATION
    buf=np.zeros(mj.mj_stateSize(model,state))
    mj.mj_getState(model,d,buf,state)
    tracks=[]
    for force in fs:
        mj.mj_setState(model,d,buf,state)
        tracks.append(history+[step(force) for _ in range(160)])
    return np.asarray(tracks)

def generate():
    rng=np.random.default_rng(42004)
    groups=[(1.2,.2,2.,.1,2.943)]
    while len(groups)<721:
        a,b=sorted(rng.uniform(.5,2,2))
        f=rng.uniform(1.5,4.5);u=rng.uniform(.1,.5)
        v=u+f*(1/b-1/a)/9.81
        if b-a>.15 and .1<v<.5 and -1.7<f/a-u*9.81<1.2:
            groups.append((a,u,b,v,f))
    paths=[];forces=[];peaks=[];demo=None
    for i,(a,u,b,v,f) in enumerate(groups):
        if i%20==0:update(f'MuJoCo    |    {i} / 721 pairs     |    10 force branches per slider')
        fs=np.r_[np.arange(1,5.1,.5),f]
        tr=np.stack([simulate(a,u,fs),simulate(b,v,fs)],axis=1)
        assert np.max(abs(tr[:,0,:161]-tr[:,1,:161]))<1e-7
        if i==0:demo=tr
        paths.append(tr[...,::20]);peaks.append(tr.max(-1));forces.append(fs)
    P=np.array(paths);F=np.array(forces)
    X=np.stack([(np.diff(P[:,0,0,:9],axis=-1)/20-.6)*3,np.repeat(F[:,[-1]]-3,8,1)],-1)
    np.savez_compressed(root/'data.npz',position=P,history=X,force=F,parameters=groups,peak=peaks,demo=demo)
    gap=abs(P[601:,:,0,-1]-P[601:,:,1,-1])
    j=gap.argmax(1)
    print(np.bincount(j,minlength=10),gap.max(1).mean(),np.mean(np.array(peaks)>118))
    assert (j==8).sum()<120 and (j==abs(F[601:]-F[601:,[-1]]).argmax(1)).sum()<120
    update('Physics verified    |    600 training pairs   +   120 evaluation pairs')
if __name__=='__main__':generate()
