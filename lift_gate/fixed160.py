from evaluate import *
def fixed(job):
    i,k,j,sub,name=job
    r=execute((i,k,j),name,2)
    return dict(**r,mode='fixed160',subset=sub)
if __name__=='__main__':
 jobs=[(*task,f'multi_{m}_{seed}') for task in tasklist() if task[0] in (35,36,39,40) for seed in SEEDS for m in ('MLP','JEPA')]
 with mp.get_context('spawn').Pool(11,initializer=assess.init) as pool,open('fixed160.jsonl','w') as f:
    for n,r in enumerate(pool.imap(fixed,jobs),1):
        print(json.dumps(r,default=float),file=f,flush=True)
        if n%12==0:status(f'Fixed 160ms control {n}/432 | cyan thumb / yellow fingers | Q close')
