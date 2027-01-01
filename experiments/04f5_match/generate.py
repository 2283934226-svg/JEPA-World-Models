import sys,os,json,hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np,mujoco as mj
sys.path.insert(0,'../04f_probe')
from physics import parameters
levels=[118,128,152,180]
N=3200
def publish(name,row):
    p=Path(f'live/{name}.tmp')
    p.write_text(json.dumps(row));p.replace('live/'+name+'.json')
def classify(y,on):
    gap=abs(y[...,0]-y[...,1])
    ok=gap.max(-1,keepdims=True)-gap<1e-8
    rev=~(ok&ok[:,:1]).any(-1)
    return 2*on.any(-1)+rev
def group(i,replay=False):
    f,params=parameters(42510,i)
    F=np.r_[np.arange(1.,5.1,.5),f]
    pilot=f+(1.5 if f<=3 else -1.5)
    pos=np.empty((4,2,2,10,160));on=np.zeros((4,2,2,10),bool)
    hist=np.empty((4,160));obs=np.empty((4,60))
    for j,(m,u) in enumerate(params):
        q=m*u*9.81
        M=mj.MjModel.from_xml_string(f"""<mujoco><option timestep=".001" integrator="Euler"/>
        <worldbody><body><joint type="slide" axis="1 0 0" limited="true"
        range="-1 .118" solreflimit=".004 1" damping="{1.5*m}" stiffness="{20*m}"
        frictionloss="{q}" solreffriction=".002 1"/>
        <geom type="box" size=".01 .01 .01" mass="{m}"/></body></worldbody></mujoco>""")
        d=mj.MjData(M);d.qvel[0]=.6
        force=d.qfrc_applied;vel=d.qvel;loc=d.qpos;fr=M.dof_frictionloss
        joint=int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        def trace(a,values):
            force[0]=a;hit=False
            for k in range(len(values)):
                fr[0]=q*(1+.3*max(0,1-abs(vel[0])/.02))
                mj.mj_step(M,d)
                assert force[0]==a
                values[k]=loc[0]*1000
                if not hit and d.nefc>1:hit=joint in d.efc_type
            return hit
        assert not trace(f,hist[j])
        assert vel[0]>.02 and loc[0]<.118
        state=mj.mjtState.mjSTATE_INTEGRATION
        buf=np.empty(mj.mj_stateSize(M,state));mj.mj_getState(M,d,buf,state)
        trace(pilot,obs[j])
        w,h=divmod(j,2)
        for l,level in enumerate(levels):
            M.jnt_range[0,1]=level/1000
            for k,act in enumerate(F):
                mj.mj_setState(M,d,buf,state)
                on[l,w,h,k]=trace(act,pos[l,w,h,k])
            if i%100==0 or replay:
                check=np.empty(160)
                for k in reversed(range(10)):
                    mj.mj_setState(M,d,buf,state)
                    assert trace(F[k],check)==on[l,w,h,k] and np.max(abs(check-pos[l,w,h,k]))<1e-7
    assert np.max(np.ptp(hist,0))<1e-7 and np.isfinite(pos).all()
    assert not ((pos[...,:-1].max(-1)>np.asarray(levels)[:,None,None,None])&~on).any()
    for l in range(3):
        mask=~on[l]
        assert np.allclose(pos[l][mask],pos[l+1][mask],rtol=0,atol=1e-7)
    y=(pos[...,-1]-hist[:,-1].reshape(1,2,2,1)).transpose(0,1,3,2)
    response=(obs[:,19::20]-hist[:,159:]).reshape(2,2,3).transpose(0,2,1)
    row=(params,F,hist[0,19::20],response,y,on.any(2),pos.max(-1).transpose(0,1,3,2))
    return row,pos if replay or on[-1].any() or i==0 else None
if __name__=='__main__':
    rows=[];counts=np.zeros((3,4),int);saved=False
    with Pool(10) as p:
        for i,(row,pos) in enumerate(p.imap(group,range(N),chunksize=4)):
            rows.append(row)
            c=classify(row[4][None],row[5][None])[0,1:]
            counts+=np.eye(4,dtype=int)[c].sum(1)
            if pos is not None and not saved:
                w=int(row[5][-1].any(-1).argmax())
                publish('sample',dict(group=i,world=w,pos=pos[:,w].round(6).tolist()))
                if row[5][-1].any():
                    np.save('example.npy',pos);saved=True
            if (i+1)%20==0:
                publish('status',dict(n=i+1,counts=counts.tolist(),caption='原始世界数   /   触限按关节约束激活判定，反转相对同一世界的 118 mm 最优动作。'))
            if (i+1)%200==0: print(i+1,counts.tolist(),flush=True)
    params,f,h,resp,y,active,peak=map(np.stack,zip(*rows))
    x=np.stack([(np.diff(h,axis=1,prepend=0)/20-.6)*3,np.repeat(f[:,[-1]]-3,8,1)],-1)
    for split in ['train','dev']:
        assert not np.intersect1d(f[:,-1],np.load('../04f_probe/'+split+'/obs.npz')['f'][:,-1]).size
        assert not set(map(tuple,params.reshape(-1,2)))&set(map(tuple,np.load('../04f_probe/'+split+'/raw.npz')['params'].reshape(-1,2)))
    assert np.unique(f[:,-1]).size==N
    np.savez_compressed('pool.npz',params=params,f=f,x=x,resp=resp,y=y,active=active,peak=peak,limits=levels)
    Path('live/phase').write_text('物理复算完成    ·    正在检查三档共同覆盖的难度组合')
