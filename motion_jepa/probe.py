import control as C
from control import *
def init():
    init_models()
    global lookup
    lookup={(x['ix'],x['j']):x for x in map(json.loads,open('../expanded_grasp/coverage.jsonl')) if x['j'] in (8,12) and x['ix']%8==5}
def work(job):
    ix,j,seed=job
    r=lookup[ix,j]
    C.plans[ix,seed]=dict(r,obj=TEST[5],seed=271001,case=ix//8,plans=[[[0.,0.],[0.,0.]]])
    return [control(ix,seed,m) for m in MODES]
if __name__=='__main__':
    assert SPLIT=='new'
    jobs=[(i,j,s) for i in range(5,72,8) for j in [8,12] for s in SEEDS]
    with mp.get_context('spawn').Pool(3,initializer=init) as pool,open('probe.jsonl','w') as f:
        for i,rows in enumerate(pool.imap(work,jobs)):
            for r in rows:print(json.dumps(r,default=float),file=f,flush=True)
            print(i+1,flush=True)
