import sys,os,json,hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np,mujoco as mj
sys.path.insert(0,'../04f_probe')
from physics import parameters
levels=[118,128,152,180,300]
N=6400
def publish(name,row):
    p=Path(f'live/{name}.tmp')
    p.write_text(json.dumps(row));p.replace('live/'+name+'.json')
def group(i,replay=False):
    f,params=parameters(43010,i)
    F=np.array([4.5,5.])
    pilot=f+(1.5 if f<=3 else -1.5)
    pos=np.empty((5,2,2,2,160));first=np.zeros((5,2,2,2),np.int16)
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
            force[0]=a;hit=0
            for k in range(len(values)):
                fr[0]=q*(1+.3*max(0,1-abs(vel[0])/.02))
                mj.mj_step(M,d)
                assert force[0]==a
                values[k]=loc[0]*1000
                if not hit and joint in d.efc_type:hit=k+1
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
                first[l,w,h,k]=trace(act,pos[l,w,h,k])
            if i%100==0 or replay:
                check=np.empty(160)
                for k in reversed(range(2)):
                    mj.mj_setState(M,d,buf,state)
                    assert trace(F[k],check)==first[l,w,h,k] and np.max(abs(check-pos[l,w,h,k]))<1e-7
    on=first>0
    assert not on[-1].any()
    assert np.max(np.ptp(hist,0))<1e-7 and np.isfinite(pos).all()
    assert not ((pos[...,:-1].max(-1)>np.asarray(levels)[:,None,None,None])&~on).any()
    for l in range(4):
        mask=~on[l]
        assert np.allclose(pos[l][mask],pos[-1][mask],rtol=0,atol=1e-7)
    y=(pos[...,-1]-hist[:,-1].reshape(1,2,2,1)).transpose(0,1,3,2)
    response=(obs[:,19::20]-hist[:,159:]).reshape(2,2,3).transpose(0,2,1)
    row=(params,np.r_[np.arange(1.,5.1,.5),f],hist[0,19::20],response,y,on.any(2),pos.max(-1).transpose(0,1,3,2),first.transpose(0,1,3,2),
         (pos[:,:,:,:,139::10]-hist[:,-1].reshape(1,2,2,1,1)).transpose(0,1,3,2,4),
         (np.diff(pos[:,:,:,:,-2:],axis=-1)[...,0]).transpose(0,1,3,2),hist[0,-1])
    return row,pos if replay  else None

if __name__=='__main__':
    rows=[];examples=[];seen=set()
    with Pool(10) as pool:
        for i,(row,_) in enumerate(pool.imap(group,range(N),chunksize=4)):
            rows.append(row)
            if i<1200 and len(seen)<6:
                for j in range(1,4):
                    for k in range(2):
                        hit=row[7][j,:,k,0]
                        if (j,k) not in seen and np.count_nonzero(hit)==1:
                            _,p=group(i,True)
                            v=np.column_stack([np.full(2,row[-1]),p[j,:,0,k]])
                            examples.append(dict(g=i,limit=levels[j],force=4.5+.5*k,mass=row[0][::2,0].tolist(),
                                first=hit.tolist(),pos=v.round(8).tolist()))
                            seen.add((j,k));publish('samples',examples)
            if (i+1)%50==0:
                publish('progress',dict(phase='physics',label=f'MuJoCo 仿真    /    {i+1:,} / 6,400 组',detail='已生成的真实轨迹自动回放   ·   点击下拉菜单切换外力和限位，拖动时间条可逐帧查看',pct=.42*(i+1)/N))
            if (i+1)%200==0: print('simulated',i+1,flush=True)
    params,f,h,resp,y,active,peak,first,tail,velocity,origin=map(np.stack,zip(*rows))
    x=np.stack([(np.diff(h,axis=1,prepend=0)/20-.6)*3,np.repeat(f[:,[-1]]-3,8,1)],-1)
    for split in ['train','dev','previous','4f7','4f8']:
        base='../04f_probe/'+split+'/'
        prev='../04f5_match/pool.npz'
        if split in ['4f7','4f8']:
            prev='../04f7_saturation/pool.npz' if split=='4f7' else '../04f8_dynamics/pool.npz'
            split='previous'
        of=np.load(prev if split=='previous' else base+'obs.npz')['f']
        op=np.load(prev if split=='previous' else base+'raw.npz')['params']
        assert not np.intersect1d(f[:,-1],of[:,-1]).size
        assert not set(map(tuple,params.reshape(-1,2)))&set(map(tuple,op.reshape(-1,2)))
    with np.load('../04f9_probe/pool.npz') as old:
        assert not np.intersect1d(f[:,-1],old['f'][:,-1]).size
        assert not set(map(tuple,params.reshape(-1,2))) & set(map(tuple,old['params'].reshape(-1,2)))
    assert np.unique(f[:,-1]).size==N
    assert not set(map(tuple,params[:3200].reshape(-1,2))) & set(map(tuple,params[3200:].reshape(-1,2)))
    assert np.allclose(h[:,-1],origin,atol=1e-10,rtol=0)
    assert np.all(params.reshape(N,2,2,2)[:,:,0,0]<params.reshape(N,2,2,2)[:,:,1,0])
    np.testing.assert_allclose(tail[...,2],y[:,:,:,:],atol=1e-8)
    np.savez_compressed('pool.npz',tail=tail,velocity=velocity,origin=origin,params=params,f=f,action_idx=[7,8],x=x,resp=resp,y=y,active=active,peak=peak,first=first,limits=levels)
    print('verified. 5N contacts',active[:,1:4,:,1].sum((0,2)),flush=True)
    publish('progress',dict(phase='infer',label='6,400 组物理核验通过    /    冻结权重推理',detail='四组网络与 10NN',pct=.47))
