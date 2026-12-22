from wrist import *
import itertools
def scenes(split):
    seed,n={'train':(77501,2),'valid':(77502,1),'test':(77503,2)}[split]
    conditions=list(itertools.product([50,56,62,68],[35,75,125],[.45,.8,1.15],range(n)))
    return [(*c,d,g,mu) for c,(d,g,mu,k) in zip(cases(seed,[6],len(conditions)),conditions)]
task=None
def run(job):
    global task
    i,c,j=job
    if not task or task.d!=c[3]:
        if task:task.camera.close()
        task=Wrist(c[3])
    r=task.run7(c,j);r['index']=i
    return r
if __name__=='__main__':
    with mp.get_context('spawn').Pool(7) as pool:
        for s in ['train','valid','test']:
            jobs=[(i,c,j) for i,c in enumerate(scenes(s)) for j in range(6,10)]
            with open(s+'-extra.jsonl','w') as f:
                for n,r in enumerate(pool.imap(run,jobs),1):
                    print(json.dumps(r),file=f,flush=True)
                    if n%12==0:print(s,n,'/',len(jobs))
