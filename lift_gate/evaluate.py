from gate import *
from decision import load_gates
def init_gates():
 global gates
 assess.init();gates=load_gates()
def run_job(job):
 i,k,j,sub,name=job
 rule=gates[name];task=(i,k,j)
 learned=execute(task,name,rule)
 fixed=execute(task,name,1)
 now=execute(task,name,0)
 results={'learned':learned,'fixed80':fixed,'now':now}
 if learned['action'] in (0,1):
    same=now if not learned['action'] else fixed
    assert all(learned[k]==same[k] for k in ['ok','slip','peak','reason'])
 assert all(x['steps'][0]==now['steps'][0] for x in results.values())
 return [dict(**x,mode=m,subset=sub) for m,x in results.items()]
if __name__=='__main__':
 jobs=[(*task,f'multi_{m}_{seed}') for task in tasklist() if task[0] in (35,36,39,40) for seed in SEEDS for m in ('MLP','JEPA')]
 with mp.get_context('spawn').Pool(11,initializer=init_gates) as pool,open('test.jsonl','w') as f:
    for h,rows in enumerate(pool.imap(run_job,jobs),1):
        for r in rows:print(json.dumps(r,default=float),file=f,flush=True)
        if h%6==0:status(f'Lift timing | {h}/{len(jobs)} paired cases | cyan thumb / yellow fingers | Q close')
