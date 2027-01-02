"""Explore variability of scrambled linear readouts. Independent label permutations."""
from score import seeds,outputs,hit,matched,win,save,np
from probe import inputs,hidden,fit,labels,M
from multiprocessing import Pool
def run(s):
    z=hidden('GRU-JEPA',s,inputs(s),False)
    mu=z[:M].mean(0);sd=z[:M].std(0)
    a=np.column_stack(((z-mu)/sd,np.ones(len(z))))
    log=[]
    for j in range(32):
        key=42920+s if not j else [42921,s,j]
        shuffled=labels[np.random.default_rng(key).permutation(M)]
        w,_,_=fit(a[:M],shuffled)
        v=(a[M:]@w[:,0]).reshape(-1,8,2)
        if j==0:np.testing.assert_allclose(v,outputs('permuted',s)[0],atol=1e-8)
        acc=(v>=0).mean(1)
        ba=(acc[hit].mean()+1-acc[~hit].mean())/2
        twin=win((v[::2]-v[1::2])*np.where(hit[::2,None],1,-1)).mean(1)[matched].mean()
        log.append(dict(seed=s,draw=j,BA=ba,twin_rank=twin))
    return log
if __name__=='__main__':
    with Pool(3) as pool:out=pool.map(run,seeds)
    save('nullcheck',sum(out,[]))
    for k in ['BA','twin_rank']:
        a=np.mean([[r[k] for r in rows] for rows in out],0)
        print(k,a[0],np.mean(a),np.min(a),np.max(a))
