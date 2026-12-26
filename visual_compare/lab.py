from experiment import *
import cv2,time,os
cv2.setNumThreads(1)
TRAIN=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,21,22,25,26,27,28,29,30,31,32,15,23,24]
TEST=[35,39,40,33,36,38,34,37]
def status(s):
    print(s,flush=True)
    Path('tmpstatus').write_text(s);Path('tmpstatus').replace('status')
def menu(i):
    b=candidates(int(lib.nearest(no.geom_feature(i))[0]))
    unique=[candidates(5)[0]]
    for action in b:
        if all(not np.allclose(action,z,atol=1e-8,rtol=0) for z in unique):unique.append(action)
    assert len(unique)>=4
    return np.stack(unique[:4])
def nearest_id(i):
    a=candidates(int(lib.nearest(no.geom_feature(i))[0]))[0]
    return next(k for k,v in enumerate(menu(i)) if np.allclose(a,v,atol=1e-8,rtol=0))
def frame(env):
    cam=env.camera
    cam.renderer.update_scene(env.trial.data,camera=cam.index,scene_option=cam.options)
    return cv2.resize(cam.renderer.render(),(64,48),interpolation=cv2.INTER_AREA)
def goal(img):
    r,g,b=img.astype('int16').transpose(2,0,1)
    yy,xx=np.where((r-b>48)&(g-b>8)&(r>90))
    h,w=np.where((b-r>48)&(b-g>48)&(b>90))
    assert len(xx) and len(w)
    ans=img.copy();ans[yy,xx]=[90,90,90]
    v=np.clip(yy+round(h.mean()-yy.mean()),0,47);u=np.clip(xx+round(w.mean()-xx.mean()),0,63)
    ans[v,u]=img[yy,xx]
    return ans
def setup(i):
    global env
    if env is None:env=MultiWrist(i)
    if env.obj!=i:
        import multi
        env.obj=i;env.obj_inertia=inertias[i].copy()
    env.gains=[1.,1.,12.];env.v=np.zeros(18);env.shift=np.zeros(3)
    return env
env=None
def init():
    global inertias,env
    import multi
    env=MultiWrist(1)
    inertias={i:env.trial.model.body(multi.NAMES[i]).inertia.copy() for i in range(1,41)}
def episode(job):
    i,seed,k,j,steps=job
    e=setup(i);c=scenes(i,seed,9)[k];a=menu(i)[j]
    e.commands=steps
    start=time.perf_counter();e.prepare(c)
    frames=[cv2.resize(e.camera.last_rgb,(64,48),interpolation=cv2.INTER_AREA)]
    goal(frames[0])
    e.replan=lambda phase:frames.append(frame(e))
    import wrist
    old=wrist.library;wrist.library=lambda:np.array([a])
    try:r=e.run7(c,0,prepared=True)
    finally:wrist.library=old
    end=time.perf_counter();f=frame(e);n=len(frames)
    while len(frames)<4:frames.append(f)
    return pack(r,job,e.trial.data.time,end-start),np.stack(frames),n
def pack(r,job,sim,wall):
    i,seed,k,j,steps=job
    return dict(obj=i,seed=seed,case=k,j=j,steps=steps,a=menu(i)[j].tolist(),sim=sim,wall=wall,**{key:r.get(key) for key in ['passed','reason','max_overlap_mm','max_relative_slip_mm','airborne_ms','placement_error_mm','mass','mu','actual_mu','rgb','shape']})
def feed(r,caption):
    with open('feed.jsonl','a') as f:f.write(json.dumps(dict(r,caption=caption))+'\n')
if __name__=='__main__':
    rng=np.random.default_rng(726)
    jobs=[(i,218000,k,(k+i)%4,(rng.uniform(-1,1,(2,2)) if k%3 else np.zeros((2,2))).tolist()) for k in range(9) for i in TRAIN]
    frames=[];counts=[]
    with mp.get_context('spawn').Pool(10,initializer=init) as pool,open('train.jsonl','w') as file:
        for ix,(r,f,n) in enumerate(pool.imap(episode,jobs)):
            frames.append(f);counts.append(n)
            print(json.dumps(r),file=file,flush=True)
            if ix%8==0 or ix==287:
                status(f'RGB collection  {ix+1}/288   |   Simulator replay    |    Q closes viewer')
                feed(r,'Collection replay')
    np.savez('images.npz',x=frames,n=counts)
    status('RGB collection complete   |   288 episodes')
