"""Fresh poses, same action templates and zero wrist residuals as branch tests."""
import control as C
from control import *
from branches import refs,SITES,SEED
def prepare():
    init_models()
    for r in C.plans.values():
        ix=r['ix'];j=refs[ix]['j'] if ix%8!=5 else (8,12)[(ix//8)%2]
        r.update(seed=SEED,j=j,a=expand.menu(r['obj'])[j],plans=[[[0.,0.],[0.,0.]]])
def work(job):
    ix,s,m=job
    return C.control(ix,s,m)
if __name__=='__main__':
    assert SPLIT=='new'
    jobs=[(i,s,m) for i in range(72) if i%8 in SITES for s in SEEDS for m in RUNS]
    with mp.get_context('spawn').Pool(4,initializer=prepare) as pool,open('closed_repeat.jsonl','w') as f:
        for n,r in enumerate(pool.imap(work,jobs),1):
            print(json.dumps(r,default=float),file=f,flush=True)
            if n%27==0:print(n,len(jobs),flush=True)
