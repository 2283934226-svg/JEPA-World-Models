from visual import *
import lab,wrist
SPLIT=os.getenv('CATALOG','old')
SEED=229100 if SPLIT=='old' else 271001
SEEDS=[2701,2702,2703]
def donor(ix):
    rng=np.random.default_rng(2755+ix//8)
    while True:
        p=rng.permutation(8)
        if not (p==np.arange(8)).any():return int(ix//8*8+p[ix%8])
def remap(ix):
    return np.random.default_rng(2777+ix).permutation(4)
def select_model(seed):
    global wm,base,ac
    wm,base,ac=models[seed]

METHODS=['Fixed','NN','PPO','MLP','JEPA-4','No-CEM','Open-loop','Fast-JEPA']
def init_eval(with_env=True):
    global wm,base,ac
    t.set_num_threads(1)
    if with_env:lab.init()
    global models
    models={}
    for seed in SEEDS:
        state=t.load(f'visual_{seed}.pt',weights_only=True)
        wm=model();wm.load_state_dict(state['jepa']);wm.eval()
        base=mlp();base.load_state_dict(state['mlp']);base.eval()
        ac=policy();ac.load_state_dict(t.load(f'ppo_{seed}.pt',weights_only=True));ac.eval()
        models[seed]=(wm,base,ac)
    select_model(SEEDS[0])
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
