from guard import *
from learn import Net,t
from collections import Counter
def load():
    nets={}
    for s in SEEDS:
        for m in ['MLP','JEPA']:
            name=f'{m}_{s}';net=Net()
            net.load_state_dict(t.load(name+'.pt',weights_only=True));nets[name]=net.eval().predict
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
    r,x=episode((i,k,j),nets.get(name));r.update(name=name,subset=subset)
    if name=='base':
        r['forecast']=[]
        for h in range(len(x)-2):
            if not x[h,14]:continue
            target=x[h+2,:3]-x[h,:3]
            errors=[np.linalg.norm(p(list(x[:h+1]))-target) for p in nets.values()]
            r['forecast'].append([h*40,np.linalg.norm(target),np.linalg.norm(target-2*x[h,3:6]),*errors])
    return r
if __name__=='__main__':
    names=['base']+list(load())
    jobs=[(*a,n) for a in tasklist() for n in names]
    json.dump(jobs,open('jobs.json','w'))
    json.dump([dict(i=i,k=k,j=j,name=n) for i,k,j,g in list(tasklist())[:8] for n in ['base','MLP_2701','JEPA_2701']],open('replay.json','w'))
    with mp.get_context('spawn').Pool(11,initializer=init) as pool,open('runs.jsonl','w') as f:
        for h,r in enumerate(pool.imap(evaluate,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if h%7==0:status(f'Paired evaluation {h}/{len(jobs)} | Cyan thumb / Yellow fingers / Red overlap | Q close')
