"""4D simulator with an adjustable spring/mass ratio."""
import mujoco as mj
import numpy as np
from pathlib import Path
import hashlib

SOURCE = Path('../04d_nonlinear/data.npz')
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == 'b1d2ef41c32cecd429e4fea70912749e386ac8571da0abed3696308d66691900'
def simulate(m,u,fs,ratio=20, limit=True):
    f=fs[-1]
    model=mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" integrator="Euler"/>
    <worldbody><body><joint type="slide" axis="1 0 0" limited="{'true' if limit else 'false'}"
    range="-1 .118" solreflimit=".004 1" damping="{1.5*m}" stiffness="{ratio*m}"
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

def sample(rng, masses, friction, stiffness):
    rows=[]
    for _ in range(2000000):
        a,b=sorted(rng.uniform(*masses,2))
        f=rng.uniform(1.5,4.5)
        u=rng.uniform(*friction)
        v=u+f*(1/b-1/a)/9.81
        if b-a>.15 and friction[0]<v<friction[1] and -1.7<f/a-u*9.81<1.2:
            rows.append((a,u,b,v,f,rng.uniform(*stiffness)))
            if len(rows)==120:
                return np.array(rows)
    raise RuntimeError("insufficient matches")

def twins(rng,reference):
    # Keep F0 and net drive F0/m - mu*g fixed. Only the pair of hidden worlds changes.
    twins=[]
    for a,u,b,v,f in reference:
        drive=f/a-9.81*u
        lo=max(.5,f/(drive+9.81*.5))
        hi=min(2.,f/(drive+9.81*.1)) if drive+9.81*.1>0 else 2.
        assert hi-lo>.15
        p,q=sorted(rng.uniform(lo,hi-.15,2))
        q+=.15
        twins.append((p,(f/p-drive)/9.81,q,(f/q-drive)/9.81,f,20.))
    return np.array(twins)

def main():
    old=np.load(SOURCE)
    ref=old['parameters'][601:]
    rng=np.random.default_rng(42005)
    usual=(.5,2.)
    heavy=(2.15,3.3)
    low=(.02,.09)
    stiff=(30.,36.)
    normal=(20.,20.)
    specs={
        'ID':np.c_[ref,np.full(120,20.)],
        'mass':sample(rng,heavy,(.1,.5),normal),
        'low_mu':sample(rng,usual,low,normal),
        'high_mu':sample(rng,usual,(.52,.70),normal),
        'spring':np.c_[ref,rng.uniform(*stiff,120)],
        'joint':sample(rng,heavy,low,stiff),
        'twin':twins(rng,ref)}
    output={}
    for domain,params in specs.items():
        ps=[];fs_all=[];peaks=[]
        for a,u,b,v,f,k in params:
            fs=np.r_[np.arange(1,5.1,.5),f]
            tr=np.stack([simulate(a,u,fs,k),simulate(b,v,fs,k)],1)
            assert np.max(abs(tr[:,0,:161]-tr[:,1,:161]))<1e-7
            ps.append(tr[...,::20]);peaks.append(tr.max(-1));fs_all.append(fs)
        p=np.array(ps);fs=np.array(fs_all)
        x=np.stack([(np.diff(p[:,0,0,:9],axis=-1)/20-.6)*3,np.repeat(fs[:,[-1]]-3,8,1)],-1)
        if domain=='ID':
            np.testing.assert_array_equal(p,old['position'][601:])
        if domain=='twin':
            np.testing.assert_allclose(x,output['ID_history'],rtol=0,atol=1e-10)
            x=output['ID_history'].copy()
        for key,val in dict(position=p,peak=peaks,history=x,force=fs,params=params).items():
            output[domain+'_'+key]=val
        print(domain,'matched',len(params),flush=True)
    assert len(np.unique(np.vstack(list(specs.values())),axis=0))==840
    assert not set(map(tuple,old['parameters'][1:601])) & set(map(tuple,np.vstack(list(specs.values()))[:,:5]))
    np.savez_compressed('eval.npz',**output)
if __name__=='__main__':
    main()
