from collect import *
if __name__=='__main__':
    variants=list(library(6)[:5])
    still=variants[4].copy();still[17]=0
    variants.append(still)
    C=cases(764055,[6],60)
    jobs=[(c,p) for c in C for p in variants]
    with mp.get_context('spawn').Pool(10,initializer=init) as pool,open('confirm.jsonl','w') as f:
        for k,r in enumerate(pool.imap(run,jobs)):
            r.update(index=k//6,plan=k%6 if k%6<5 else '75_static')
            print(json.dumps(r),file=f,flush=True)
            if k%30==29:print('confirm',k+1,'/360')
    rows=list(map(json.loads,open('confirm.jsonl')))
    for j in range(6):
        g=rows[j::6];print(g[0]['plan'],sum(r['passed'] for r in g),sum(r['reason']=='penetration limit' for r in g))
