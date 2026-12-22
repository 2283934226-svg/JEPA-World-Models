from wrist import *
splits={'train':(763051,12),'valid':(763052,4),'test':(763053,10)}
def scenes(split):
    seed,n=splits[split]
    return cases(seed,[6,0,6,11,6],n)
if __name__=='__main__':
    with mp.get_context('spawn').Pool(10,initializer=init) as pool:
        for split in splits:
            C=scenes(split)
            jobs=[(c,p) for c in C for p in library(c[0])]
            with open(split+'.jsonl','w') as f:
                for k,r in enumerate(pool.imap(run,jobs)):
                    r.update(index=k//6,plan=k%6)
                    print(json.dumps(r),file=f,flush=True)
                    if (k+1)%12==0 or k+1==len(jobs):print(split,k+1,'/',len(jobs))
