from wrist import *
cache=None
def run(job):
    global cache
    case,j,g,shift=job
    if not cache or cache.d!=case[3]:
        if cache:cache.camera.close()
        cache=Wrist(case[3])
    cache.gains=g;cache.shift=np.array(shift)
    r=cache.run7(case,j);r.pop('feedback');r.update(shift=shift)
    return r
def scenes(d,seed,n):
    return [(*c,d,[55,95,125][k%3] if d>2 else 10,[.5,.85,1.1][(k//3+k)%3]) for k,c in enumerate(cases(seed,[6],n))]
def batch(pool,label,jobs):
    rows=[]
    with open(label+'.jsonl','w') as f:
        for k,r in enumerate(pool.imap(run,jobs),1):
            rows.append(r);print(json.dumps(r),file=f,flush=True)
            if k%24==0 or k==len(jobs):print(label,k,'/',len(jobs))
    return rows
def score(g):
    return (sum(r['passed'] for r in g),-sum(r['reason']=='penetration limit' for r in g),sum(r['reward'] for r in g))
base=[0.,0.,12.]
zero=[0.,0.,0.]
if __name__=='__main__':
    rng=np.random.default_rng(829)
    best={}
    with mp.get_context('spawn').Pool(7) as pool:
        for d in [68,72,62,1,2]:
            options=[]
            if d>2:
                for j in [0,6,7,4]:
                    for g in [[.6,.6,8.],[1.,1.,12.],[1.4,-.7,6.]]:
                        options.append([j,g,zero])
                C=scenes(d,81001+d,6)
            else:
                for k in range(64):
                    options.append([0,[.6,.45,6.],rng.normal([0.,0.,-.002],[.003,.005,.003]).tolist()])
                C=scenes(d,81001+d,1)
            rows=batch(pool,'search'+str(d),[(c,*opt) for opt in options for c in C])
            def rank(k):
                a=rows[k*len(C):(k+1)*len(C)]
                return score(a) if d>2 else (a[0]['passed'],a[0]['opposed_ms'],a[0]['supporting_hand_ms'],a[0]['reward'])
            opts=[options[k] for k in sorted(range(len(options)),key=rank,reverse=True)[:4]]
            v=batch(pool,'valid'+str(d),[(c,*opt) for opt in opts for c in scenes(d,82001+d,4)])
            best[d]=opts[max(range(4),key=lambda k:score(v[k*4:k*4+4]))]
            print('chosen',d,best[d])
            Path('tmp.json').write_text(json.dumps(best));Path('policy.json').replace('previous.json') if False else None
            Path('tmp.json').replace('policy.json')
        jobs=[]
        for d in best:
            j,g,x=best[d]
            for c in scenes(d,83001+d,18 if d>2 else 9):
                jobs.extend([(c,j,base,x),(c,j,g,x)])
        rows=batch(pool,'test',jobs)
        for d in best:
            group=[x for x in rows if x['diameter']==d]
            print('result',d,len(group)//2,score(group[::2]),score(group[1::2]))
