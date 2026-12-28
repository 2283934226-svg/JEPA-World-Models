import assess as a
from assess import *
def initialize():
    a.init()
    for s in SEEDS:
        a.nets[f'multi_JEPA_{s}'].idm=a.nets[f'multi_MLP_{s}'].idm
if __name__=='__main__':
    jobs=[(*z,f'multi_JEPA_{s}') for z in tasklist() if z[0] in (35,36,39,40) for s in SEEDS]
    with mp.get_context('spawn').Pool(3,initializer=initialize) as pool,open('shared.jsonl','w') as f:
        for n,r in enumerate(pool.imap(evaluate,jobs),1):
            r['name']=r['name'].replace('multi_JEPA','shared_JEPA')
            print(json.dumps(r,default=float),file=f,flush=True)
            if n%12==0:print('same MLP-IDM',n,len(jobs))
