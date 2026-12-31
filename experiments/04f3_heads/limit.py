"""Only alter the joint limit after restoring the pre-probe integration state."""
from pathlib import Path
import numpy as np, mujoco as mj, json
from multiprocessing import Pool
base=Path('../04f_probe')
old=dict(np.load(base/'dev/raw.npz'))
def group(i):
    f=old['force'][i]
    assert (np.ptp(f[280:].reshape(10,160),axis=1)==0).all()
    out=np.zeros((2,4,10,160));active=np.zeros_like(out,dtype=bool)
    for j,(m,u) in enumerate(old['params'][i]):
        q=m*u*9.81
        M=mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" integrator="Euler"/>
        <worldbody><body><joint type="slide" axis="1 0 0" limited="true"
        range="-1 .118" solreflimit=".004 1" damping="{1.5*m}" stiffness="{20*m}"
        frictionloss="{q}" solreffriction=".002 1"/>
        <geom type="box" size=".01 .01 .01" mass="{m}"/></body></worldbody></mujoco>""")
        d=mj.MjData(M)
        d.qvel[0]=.6
        joint=int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        def trace(force):
            pos=np.empty(len(force));on=np.zeros(len(force),bool)
            for h,v in enumerate(force):
                d.qfrc_applied[0]=v
                M.dof_frictionloss[0]=q*(1+.3*max(0,1-abs(d.qvel[0])/.02))
                mj.mj_step(M,d)
                assert d.qfrc_applied[0]==v
                pos[h]=d.qpos[0]*1000
                on[h]=joint in d.efc_type
            return pos,on
        hist=trace(f[:160])[0]
        assert np.max(abs(hist-old['pos'][i,j,:160]))<1e-7
        state=mj.mjtState.mjSTATE_INTEGRATION
        buf=np.empty(mj.mj_stateSize(M,state));mj.mj_getState(M,d,buf,state)
        def branch(lim,seq):
            M.jnt_range[0,1]=lim
            mj.mj_setState(M,d,buf,state)
            return trace(seq)
        for k in (160,220):
            obs=branch(.118,f[k:k+60])[0]
            assert np.max(abs(obs-old['pos'][i,j,k:k+60]))<1e-7
        for l,lim in enumerate([.118,.300]):
            for k in range(10):
                out[l,j,k],active[l,j,k]=branch(lim,f[280+160*k:440+160*k])
            for k in reversed(range(10)):
                a,b=branch(lim,f[280+160*k:440+160*k])
                assert np.allclose(a,out[l,j,k],rtol=0,atol=1e-7) and np.array_equal(b,active[l,j,k])
    assert np.max(abs(out[0].reshape(4,-1)-old['pos'][i,:,280:]))<1e-7
    assert np.isfinite(out).all()
    keep=~active[0].any(-1)
    assert np.allclose(out[0][keep],out[1][keep],rtol=0,atol=1e-7)
    return out,active
if __name__=='__main__':
    rows=[]
    with Pool(6) as p:
        for n,item in enumerate(p.imap(group,range(200)),1):
            rows.append(item)
            if n==1 or n%5==0:
                Path('limit.tmp').write_text(json.dumps(dict(groups=n,pos=rows[0][0][:,2:,8].tolist())))
                Path('limit.tmp').replace('limit.json')
                print(n,'verified',flush=True)
    x,a=map(np.stack,zip(*rows))
    np.savez_compressed('mechanics.npz',pos=x,active=a,force=old['force'][:,280::160])
