"""4F paired worlds. Positions in mm, applied forces in N, time steps in ms."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import mujoco as mj

SPLIT={'train':42110,'dev':42111,'test':42112}
EPS=1e-7

def parameters(seed,i):
    rng=np.random.default_rng([seed,i])
    while True:
        a,b=sorted(rng.uniform(.5,2,2))
        f=rng.uniform(1.5,4.5)
        u=rng.uniform(.1,.5)
        drive=f/a-u*9.81
        v=(f/b-drive)/9.81
        if b-a>.15 and .1<v<.5 and -1.7<drive<1.2:
            break
    low=max(.5,f/(drive+9.81*.5))
    high=min(2.,f/(drive+9.81*.1)) if drive+9.81*.1>0 else 2.
    p,q=sorted(rng.uniform(low,high-.15,2))
    q+=.15
    return f,np.array([[a,u],[b,v],[p,(f/p-drive)/9.81],[q,(f/q-drive)/9.81]])

def run_slider(m,u,forces):
    base=m*u*9.81
    model=mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" integrator="Euler"/>
    <worldbody><body><joint type="slide" axis="1 0 0" limited="true"
    range="-1 .118" solreflimit=".004 1" damping="{1.5*m}" stiffness="{20*m}"
    frictionloss="{base}" solreffriction=".002 1"/>
    <geom type="box" size=".01 .01 .01" mass="{m}"/></body></worldbody></mujoco>""")
    d=mj.MjData(model)
    d.qvel[0]=.6
    fr=model.dof_frictionloss
    force=d.qfrc_applied
    def trace(n,f):
        z=np.empty((n,2))
        force[0]=f
        for j in range(n):
            fr[0]=base*(1+.3*max(0,1-abs(d.qvel[0])/.02))
            mj.mj_step(model,d)
            z[j]=d.qpos[0]*1000,force[0]
        return z
    hist=trace(160,forces[0])
    assert d.qvel[0]>.02 and hist[-1,0]<118
    state=mj.mjtState.mjSTATE_INTEGRATION
    buf=np.empty(mj.mj_stateSize(model,state))
    mj.mj_getState(model,d,buf,state)
    friction=fr[0]
    def branch(k):
        fr[0]=friction
        mj.mj_setState(model,d,buf,state)
        return trace(60 if k<2 else 160,forces[k])
    tracks=[branch(k) for k in range(12)]
    err=0.
    for k in reversed(range(12)):
        rep=branch(k)
        assert np.all(rep[:,1]==forces[k]) and np.all(tracks[k][:,1]==forces[k])
        err=max(err,np.max(abs(rep[:,0]-tracks[k][:,0])))
    assert np.isfinite(err) and err<EPS
    all_steps=np.concatenate([hist]+tracks)
    assert np.isfinite(all_steps).all()
    return all_steps,err

def group(key):
    f,params=parameters(*key)
    acts=np.r_[f,f+(1.5 if f<=3 else -1.5),np.arange(1.,5.1,.5),f]
    results=[run_slider(m,u,acts) for m,u in params]
    z=np.stack([r[0] for r in results])
    err=np.max(np.ptp(z[:,:160,0],axis=0))
    assert err<EPS and np.all(z[:,:,1]==z[0,:,1])
    assert np.array_equal(z[:,160:220,0],z[:,-160:-100,0])
    return params,z[:,:,0],z[0,:,1],(err,max(r[1] for r in results))

def generate(split,n):
    out=Path(split)
    out.mkdir(exist_ok=False)
    with Pool(8) as pool:
        rows=[]
        for i,row in enumerate(pool.imap(group,[(SPLIT[split],i) for i in range(n)],chunksize=4)):
            rows.append(row)
            if (i+1)%100==0: print(split,i+1,n,flush=True)
    params,pos,forces,errs=map(np.stack,zip(*rows))
    del rows
    h=pos[:,0,19:160:20]
    f=forces[:,280::160]
    x=np.stack([(np.diff(h,axis=1,prepend=0)/20-.6)*3,np.repeat(f[:,[-1]]-3,8,1)],-1)
    assert np.unique(f[:,-1]).size==n
    for s in SPLIT:
        if s!=split and Path(s,'obs.npz').exists():
            prev=np.load(Path(s,'obs.npz'))
            assert not np.intersect1d(prev['f'][:,-1],f[:,-1]).size
            other=np.load(Path(s,'raw.npz'))['params']
            assert not set(map(tuple,params.reshape(-1,2))) & set(map(tuple,other.reshape(-1,2)))
    # n x worlds x H/P x time x sliders. No mass order is passed to the network.
    resp=(pos[:,:,179:280:20]-pos[:,:,159:160]).reshape(n,2,2,2,3).transpose(0,1,3,4,2)
    truth=(pos[:,:,299::20]-pos[:,:,159:160]).reshape(n,2,2,10,8).transpose(0,1,3,4,2)
    assert np.array_equal(resp[:,:,0],truth[:,:,9,:3])
    np.savez_compressed(out/'obs.npz',x=x,f=f,resp=resp)
    np.savez_compressed(out/'truth.npz',y=truth)
    np.savez_compressed(out/'raw.npz',params=params,pos=pos,force=forces,errors=errs)
    print('max history and replay discrepancies mm',errs.max(0))

def pilot():
    resp=np.load('dev/obs.npz')['resp']
    y=np.load('dev/truth.npz')['y']
    gap=abs(y[:,:,:,-1,0]-y[:,:,:,-1,1])
    r=gap.max(-1,keepdims=True)-gap
    floor=r.mean(1).min(1)
    conflict=~(r<=1e-8).all(1).any(1)
    out=dict(conflicts=int(conflict.sum()),floor_mm=float(floor.mean()))
    for c,label in enumerate(('H','P')):
        means=resp[:,:,c]
        sn=np.linalg.norm(np.diff(np.sort(means,-1),axis=1).reshape(len(r),-1),axis=1)/.25
        out[label+'_signal_quartiles']=np.percentile(sn,[25,50,75]).tolist()
        out[label+'_identical']=float(np.mean(sn<1e-6))
        # 256 paired draws per world. Marginalise the two possible slider orders.
        err=np.random.default_rng(42131).normal(0,.25,(len(r),2,256,3,2))
        obs=np.sort(means[:,:,None]+err,axis=-1)
        def loglik(mu):
            return -.5*(((obs-mu[:,None,None])/.25)**2).sum(-1)
        ll=np.stack([np.logaddexp(loglik(m),loglik(m[...,::-1])).sum(-1)
                     for m in (means[:,0],means[:,1])],-1)
        post=np.exp(ll-ll.max(-1,keepdims=True))
        post/=post.sum(-1,keepdims=True)
        j=np.einsum('nwrt,nta->nwra',post,r).argmin(-1)
        losses=np.take_along_axis(r,j,axis=2)
        out[label+'_privileged_mm']=float(losses.mean())
    out['pass']=bool(conflict.any() and out['P_identical']<1 and out['P_privileged_mm']<out['H_privileged_mm'])
    Path('dev/pilot.json').write_text(json.dumps(out,indent=2))
    print(out)
    assert out['pass']

if __name__=='__main__':
    split=sys.argv[1]
    if split=='dev':
        generate(split,200)
        pilot()
    elif split=='train':
        assert json.loads(Path('dev/pilot.json').read_text())['pass']
        generate(split,600)
    elif split=='test':
        from lock import validate
        generate(split,validate())
