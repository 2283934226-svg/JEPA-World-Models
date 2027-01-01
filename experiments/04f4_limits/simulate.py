"""Only alter the joint limit after restoring the pre-probe integration state."""
from pathlib import Path
import numpy as np, mujoco as mj, json
from multiprocessing import Pool
base=Path('../04f_probe')
limits=[118,142,166,128,152,180]
def group(i):
    f=old['force'][i]
    assert (np.ptp(f[280:].reshape(10,160),axis=1)==0).all()
    out=np.zeros((len(levels),4,10,160));active=np.zeros_like(out,dtype=bool)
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
        for l,lim in enumerate(np.array(levels)/1000.):
            for k in range(10):
                out[l,j,k],active[l,j,k]=branch(lim,f[280+160*k:440+160*k])
            for k in reversed(range(10)):
                a,b=branch(lim,f[280+160*k:440+160*k])
                assert np.allclose(a,out[l,j,k],rtol=0,atol=1e-7) and np.array_equal(b,active[l,j,k])
    assert np.max(abs(out[0].reshape(4,-1)-old['pos'][i,:,280:]))<1e-7
    assert np.isfinite(out).all()
    keep=~active[0].any(-1)
    for alt in out[1:]: assert np.allclose(out[0][keep],alt[keep],rtol=0,atol=1e-7)
    return out,active
def publish(name,info):
    tmp=Path('live/'+name+'.tmp');tmp.write_text(json.dumps(info));tmp.replace('live/'+name+'.json')
if __name__=='__main__':
    from hashlib import sha256
    lock=json.loads((base/'lock.json').read_text())['plan']['sha256']
    for split,N,start in [('dev',200,0),('train',600,200)]:
        key=split+'/raw.npz'
        assert sha256((base/key).read_bytes()).hexdigest()==lock[key]
        old=dict(np.load(base/key));levels=limits if split=='dev' else limits[:3]
        pos=[];flags=[]
        with Pool(8) as pool:
            for n,(x,a) in enumerate(pool.imap(group,range(N)),1):
                if n==1 and split=='dev':
                    publish('sample',{'pos':x[:,2:,:9].round(6).tolist()})
                    np.save('example.npy',x)
                pos.append(x[:,:,:,19::20].copy());flags.append(a.any(-1))
                if n==1 or n%5==0:publish('sim',{'n':start+n})
                if n%50==0:print(split,n,'verified',flush=True)
        y=(np.stack(pos)-old['pos'][:,None,:,159,None,None]).reshape(N,len(levels),2,2,10,8).transpose(0,1,2,4,5,3)
        np.testing.assert_allclose(y[:,0],np.load(base/split/'truth.npz')['y'],rtol=0,atol=1e-7)
        np.savez_compressed(split+'.npz',y=y,active=np.stack(flags).reshape(N,len(levels),2,2,10).any(3),limits=levels)
    Path('live/phase').write_text('800 组轨迹复算完成    ·    正在准备对照训练')
