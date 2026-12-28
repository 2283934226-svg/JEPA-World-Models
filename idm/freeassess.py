from guard import *
from freelearn import Net,t
from collections import Counter
def load():
    nets={}
    for s in SEEDS:
        for m in ['MLP','JEPA']:
            name=f'{m}_{s}';net=Net()
            net.load_state_dict(t.load('free_'+name+'.pt',weights_only=True));nets[name]=net.eval().predict
    nets['frozen']='off'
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
    return r
if __name__=='__main__':
    names=list(load())[:-1]
    jobs=[(*a,n) for a in tasklist() for n in names]
    json.dump(jobs,open('freejobs.json','w'))
    with mp.get_context('spawn').Pool(10,initializer=init) as pool,open('freepartial.jsonl','w') as f:
        for h,r in enumerate(pool.imap(evaluate,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if h%6==0:status(f'Free wrist evaluation {h}/{len(jobs)} | Cyan thumb / Yellow fingers / Red overlap | Q close')
