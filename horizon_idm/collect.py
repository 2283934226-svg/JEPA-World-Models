from guard import *
def trial(z):
    n,task=z
    p=explore(78001+n)
    gain=task[-1]
    r,x=episode(task[:3],lambda s:p(s)*gain)
    return [*task,r['ok'],r['reason']],x
if __name__=='__main__':
    jobs=[(i,k,j,g) for k in range(9) for i in [37,38,39,40,33,34,35,36] for j in ([3,19,15,1,7] if i>=37 else [3,1,15]) for g in (0.0,.65)]
    keep=[];ids=[]
    with mp.get_context('spawn').Pool(11,initializer=lab.init) as pool,open('selection.jsonl','w') as f:
        for n,(r,x) in enumerate(pool.imap(trial,enumerate(jobs))):
            print(json.dumps(r),file=f,flush=True)
            if r[-2]:
                assert x.shape==(20,32)
                keep.append(x);ids.append(n)
            if n%12==11:status(f'Sampling {n+1}/{len(jobs)} | {len(ids)} successes | Cyan thumb / Yellow fingers')
    np.savez_compressed('goals.npz',x=keep,ids=ids,jobs=jobs)
