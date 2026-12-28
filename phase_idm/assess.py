from guard import *
from goals import Net,t,Goals,dims,H
from collections import Counter
class Planner:
    def __init__(self,net,idm,multi):
        self.net=net;self.idm=idm;self.multi=multi;self.log=[]
    @t.inference_mode()
    def __call__(self,states):
        if len(states)==1:self.log=[]
        hist=t.tensor(np.array(([states[0]]*2+states[-3:])[-3:]),dtype=t.float32)[None]
        mask=t.tensor([[float(len(states)+h<=20 and (self.multi or h==1)) for h in H]])
        y=self.net(hist,mask)[0][0]*self.net.scale
        self.log.append([v.tolist() if valid else None for v,valid in zip(y,mask[0])])
        x=hist[:,-1]
        return self.idm(x,x[:,dims]+y[0])[0][0].numpy()
def load():
    nets={}
    for m in ['multi']:
        for s in SEEDS:
            for kind in ['MLP','JEPA']:
                name=f'{kind}_{s}';key=m+'_'+name
                idm=Net();idm.load_state_dict(t.load(name+'.pt',weights_only=True))
                net=Goals();net.load_state_dict(t.load(key+'.pt',weights_only=True))
                nets[key]=Planner(net.eval(),idm.eval(),True);nets[key].active={'safe':1,'damped':2,'adaptive':3,'hybrid':4,'early':5,'late':6}.get(os.getenv('MODE'),0)
    return nets
def init():
    global nets
    lab.init();nets=load()
def tasklist():
    rows=json.load(open('../pose_risk/early_choices.json'))
    for k in range(9):
        for i in [35,36,39,40,33,34,37,38]:
            vote=Counter(r['j'] for r in rows if r['i']==i and r['k']==k)
            j=min(vote,key=lambda j:(-vote[j],j))
            yield i,k,j,'main'
            if i in [35,36,39,40]:yield i,k,19 if j==3 else 3,'alternate'
def evaluate(job):
    i,k,j,subset,name=job
    r,x=episode((i,k,j),nets.get(name));r.update(name=name,subset=subset,goals=nets[name].log if r['ms'] else [])
    return r
if __name__=='__main__':
    mode=os.getenv('MODE','base');names=list(load())
    jobs=[(*a,n) for a in tasklist() if a[0] in (35,36,39,40) for n in names]
    json.dump(jobs,open('jobs.json','w'))
    if mode=='base':json.dump([dict(i=i,k=k,j=j,name=n) for i,k,j,g in list(tasklist())[:8] for n in ['multi_MLP_2701','multi_JEPA_2701']],open('replay.json','w'))
    with mp.get_context('spawn').Pool(11,initializer=init) as pool,open(mode+'.jsonl','w') as f:
        for h,r in enumerate(pool.imap(evaluate,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if h%6==0:status(f'{mode} | physics {h}/{len(jobs)} | Cyan thumb / Yellow fingers / Red overlap | Q close')
