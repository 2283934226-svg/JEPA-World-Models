from evaluate import *
def initialize():
    global images
    init_eval()
    images=np.load(SPLIT+'.npy')
    with t.inference_mode():
        for p in range(3):decide('Fast-JEPA',images[0],goal(images[0]),p,t.zeros(6))
@t.inference_mode()
def control(ix,seed,mode,display=None):
    select_model(seed)
    i=TEST[ix%8];k=ix//8
    t.manual_seed(230000+10*i+k)
    e=setup(i) if display is None else display
    c=scenes(i,SEED,9)[k]
    e.window=None
    times=[];plans=[]
    start=time.perf_counter();e.prepare(c)
    img=cv2.resize(e.camera.last_rgb,(64,48),interpolation=cv2.INTER_AREA)
    assert np.array_equal(img,images[ix])
    if mode=='shuffle':img=images[donor(ix)]
    target=goal(img);actions=t.zeros(3,6)
    def replan(phase):
        current=frame(e) if phase else img
        tic=time.perf_counter_ns()
        if mode=='blank':current=target_img=np.full_like(current,128)
        else:target_img=target
        actions[phase:]=decide('Fast-JEPA',current,target_img,phase,actions[phase-1],i)
        times.append((time.perf_counter_ns()-tic)/1e6)
        e.commands=actions[1:,4:].tolist();plans.append(actions.tolist())
    e.replan=replan;replan(0)
    slot=int(actions[0,:4].argmax())
    j=int(remap(ix)[slot]) if mode=='remap' else slot
    a=menu(i)[j]
    if display is not None:
        e.window=e;e.j=j;e.times=times;e.view.azimuth=a[10]+125
    old=wrist.library;wrist.library=lambda:np.array([a])
    try:r=e.run7(c,0,mode if display is not None else None,prepared=True)
    finally:wrist.library=old
    row=pack(r,(i,SEED,k,j,e.commands),e.trial.data.time,time.perf_counter()-start)
    row.update(ix=ix,train_seed=seed,mode=mode,slot=slot,plans=plans,ms=times)
    return row
def job(args):return control(*args)
if __name__=='__main__':
    modes=['normal','blank','shuffle','remap'] if SPLIT=='old' else ['normal']
    jobs=[(ix,s,m) for ix in range(72) for s in SEEDS for m in modes]
    path=Path('closed_'+SPLIT+'.jsonl')
    n=len(path.read_text().splitlines()) if path.exists() else 0
    with mp.get_context('spawn').Pool(10,initializer=initialize) as pool,path.open('a') as f:
        for idx,r in enumerate(pool.imap(job,jobs[n:]),1+n):
            print(json.dumps(r),file=f,flush=True)
            if idx%12==0:
                msg=f'Fast-JEPA   |   {SPLIT} set   {idx}/{len(jobs)}   |   3 seeds   |   Q closes viewer'
                print(msg);Path('status').write_text(msg)
