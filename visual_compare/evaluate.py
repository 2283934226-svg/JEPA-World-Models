from visual import *
import lab,wrist
SEED=229100
METHODS=['Fixed','NN','PPO','MLP','JEPA-4','No-CEM','Open-loop','Fast-JEPA']
def init_eval(with_env=True):
    global wm,base,ac
    t.set_num_threads(1)
    if with_env:lab.init()
    state=t.load('visual.pt',weights_only=True)
    wm=model();wm.load_state_dict(state['jepa']);wm.eval()
    base=mlp();base.load_state_dict(state['mlp']);base.eval()
    ac=policy();ac.load_state_dict(t.load('ppo.pt',weights_only=True));ac.eval()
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
def decide(name,img,target,phase,prev,obj=1):
    if name in ('Fixed','NN'):return candidates4()[nearest_id(obj) if name=='NN' else 0]
    if name=='PPO':
        h=ac(t.from_numpy(obs(img)))
        a=candidates4()[h[:4].argmax()];a[1:,4:]=h[4:8].tanh().view(2,2);return a
    if name=='MLP':
        x=t.from_numpy(obs(img))
        def cost(actions):
            s=base(t.cat((x.expand(len(actions),-1),actions.flatten(1)),1)).sigmoid()
            return .6*s[:,1]-s[:,0]
        return search(candidates4()[1:2],phase,cost)[0]
    info={'pixels':pixels(img)[None,None],'goal':pixels(target)[None,None],'action':prev[None,None]}
    def cost(actions):
        return wm.get_cost({k:v[:,None].expand(-1,len(actions),*v.shape[1:]) for k,v in info.items()},actions[None])[0]
    if name=='JEPA-4':
        x=candidates4();return x[cost(x).argmin()]
    proposal=wm.get_action(info,horizon=3-phase)
    if name=='No-CEM':return project(proposal,phase)[0]
    return search(proposal,phase,cost)[0]
@t.inference_mode()
def trial(job):
    i,k,name=job
    t.manual_seed(230000+10*i+k)
    e=setup(i);c=scenes(i,SEED,9)[k]
    times=[];plans=[]
    start=time.perf_counter();e.prepare(c)
    img=cv2.resize(e.camera.last_rgb,(64,48),interpolation=cv2.INTER_AREA)
    target=goal(img);actions=t.zeros(3,6)
    def replan(phase):
        if phase and name not in ('Fast-JEPA','No-CEM'):return
        current=frame(e) if phase else img
        tic=time.perf_counter_ns()
        a=decide(name,current,target,phase,actions[phase-1],i)
        actions[phase:]=a
        times.append((time.perf_counter_ns()-tic)/1e6)
        e.commands=actions[1:,4:].tolist();plans.append(actions.tolist())
    e.replan=replan;replan(0)
    j=int(actions[0,:4].argmax());a=menu(i)[j]
    old=wrist.library;wrist.library=lambda:np.array([a])
    try:r=e.run7(c,0,prepared=True)
    finally:wrist.library=old
    wall=time.perf_counter()-start
    row=pack(r,(i,SEED,k,j,e.commands),e.trial.data.time,wall)
    row.update(method=name,plans=plans,ms=times,spawn=r['spawn'],target=r['target'])
    return row
def warm(with_env=True):
    init_eval(with_env)
    with t.inference_mode():
        z=np.load('images.npz')['x'][0,0]
        for name in METHODS:
            decide(name,z,goal(z),0,t.zeros(6))
        for p in (1,2):decide('Fast-JEPA',z,goal(z),p,t.zeros(6))
if __name__=='__main__':
    jobs=[(i,k,name) for k in range(9) for i in TEST for name in METHODS]
    if 'smoke' in sys.argv:
        warm()
        for job in jobs[:8]:
            r=trial(job);print(job,r['reason'],r['ms'])
        sys.exit()
    status('Paired test | initializing 8 methods')
    with mp.get_context('spawn').Pool(9,initializer=warm) as pool,open('test.jsonl','w') as f:
        for ix,r in enumerate(pool.imap(trial,jobs)):
            print(json.dumps(r),file=f,flush=True)
            if ix%8==7:
                status(f'Paired evaluation   {(ix+1)//8}/72 scenes   |   {ix+1}/{len(jobs)} trials   |   Q close')
                feed(r,'Fast-JEPA | replay')
