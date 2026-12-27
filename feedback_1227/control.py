from learn import *
import lab,wrist
SPLIT=os.getenv('CATALOG','old')
SEED=229100 if SPLIT=='old' else 271001
def init_models(sim=True):
    global models,images
    t.set_num_threads(1)
    if sim:lab.init()
    models={s:load(s,'random') for s in SEEDS}
    images=np.load(SPLIT+'.npy')
def encode(menu4):
    block=t.zeros(4,28);block[:,:4]=t.eye(4)
    block[:,4:26]=t.tensor(np.stack([feature(a) for a in menu4]))
    return block
def project(p,phase):
    y=t.zeros_like(p)
    if not phase:y[:,0,:4]=nn.functional.one_hot(p[:,0,:4].argmax(-1),4).float()
    idx=int(not phase)
    y[:,idx:,4:]=p[:,idx:,4:].clamp(-1,1)
    return y
def candidates4():
    y=t.zeros(4,3,6);y[:,0,:4]=t.eye(4);return y
def search(proposal,phase,cost):
    ref=project(proposal,phase)
    mean=ref;sd=t.ones_like(mean)*.65
    best=ref;val=float('inf')
    for _ in range(2):
        p=mean+sd*t.randn(24,3-phase,6)
        p[0]=ref[0];p[1]=best[0]
        if not phase:p[2:6]=candidates4()
        y=project(p,phase);loss=cost(y)
        assert t.isfinite(loss).all()
        ids=loss.argsort()[:5]
        if loss[ids[0]]<val:best=y[ids[:1]];val=float(loss[ids[0]])
        elite=y[ids];mean=elite.mean(0,keepdim=True);sd=elite.std(0,unbiased=False,keepdim=True).clamp_min(.05)
    final=project(mean,phase)
    return final if cost(final)[0]<val else best
def expand(a,phase,choices):
    u=t.zeros(len(a),3-phase,28)
    if phase==0:u[:,0]=choices[a[:,0,:4].argmax(1)]
    u[:,:,26:]=a[:,:,4:]
    return u
def plan(m,z,g,prev,phase,choices):
    proposal=t.zeros(1,3-phase,6);cur=z
    for step in range(3-phase):
        mu=m.intent_actor.action_mean(cur,m.goal_intent(cur,g,3-phase-step),m.action_encoder(prev))
        if phase+step==0:proposal[:,step,:4]=mu[:,:4]
        else:proposal[:,step,4:]=mu[:,26:].clamp(-1,1)
        u=expand(proposal,phase,choices)[:,:step+1]
        prev=u[:,-1]
        cur=m.predict_prefix(z[:,None],u,last_only=True)[:,0]
    def cost(a):
        pred=m.predict_prefix(z.expand(len(a),-1)[:,None],expand(a,phase,choices),last_only=True)[:,0]
        return (pred-g).square().sum(1)
    return search(proposal,phase,cost)[0]
@t.inference_mode()
def control(ix,seed,mode,display=None):
    m,fb=models[seed]
    i=TEST[ix%8];k=ix//8
    t.manual_seed(230000+10*i+k)
    e=setup(i) if display is None else display
    c=scenes(i,SEED,9)[k];e.window=None
    times=[];plans=[];samples=[]
    start=time.perf_counter();e.prepare(c)
    img=cv2.resize(e.camera.last_rgb,(64,48),interpolation=cv2.INTER_AREA)
    assert np.max(np.abs(img.astype(int)-images[ix]))<=1
    target=goal(img);actions=t.zeros(3,6)
    # Counterbalance the test slots identically in both arms.
    order=np.random.default_rng(80100+ix).permutation(4)
    choices=encode(menu(i)[order])
    def replan(phase):
        current=frame(e) if phase else img
        tic=time.perf_counter_ns()
        z,g=m.encode({'pixels':pixels(np.stack([current,target]))[None]})['emb'][0].split(1)
        sig=list(map(float,e.meter[:2])) if phase else [0.,0.]
        samples.append(sig)
        if phase and mode=='feedback':z=fb(z,t.tensor([sig]))
        prev=expand(actions[None],0,choices)[:,phase-1] if phase else t.zeros(1,28)
        actions[phase:]=plan(m,z,g,prev,phase,choices)
        times.append((time.perf_counter_ns()-tic)/1e6)
        e.commands=actions[1:,4:].tolist();plans.append(actions.tolist())
    e.replan=replan;replan(0)
    slot=int(actions[0,:4].argmax());j=int(order[slot]);a=menu(i)[j]
    if display is not None:
        e.window=e;e.j=j;e.slot=slot;e.times=times;e.view.azimuth=a[10]+125
    old=wrist.library;wrist.library=lambda:np.array([a])
    try:r=e.run7(c,0,mode if display is not None else None,prepared=True)
    finally:wrist.library=old
    row=pack(r,(i,SEED,k,j,e.commands),e.trial.data.time,time.perf_counter()-start)
    row.update(ix=ix,train_seed=seed,mode=mode,slot=slot,order=order.tolist(),plans=plans,ms=times,signals=samples)
    return row
def job(args):return control(*args)
if __name__=='__main__':
    jobs=[(ix,s,m) for ix in range(72) for s in SEEDS for m in ('visual','feedback')]
    path=Path('closed_'+SPLIT+'.jsonl')
    n=len(path.read_text().splitlines()) if path.exists() else 0
    with mp.get_context('spawn').Pool(10,initializer=init_models) as pool,path.open('a') as f:
        for idx,r in enumerate(pool.imap(job,jobs[n:]),1+n):
            print(json.dumps(r),file=f,flush=True)
            if idx%12==0:status(f'{SPLIT} set | paired contacts test {idx}/{len(jobs)}   |   seeds 2701, 2702, 2703')
