from experiment import *
import experiment as ex
def rollout(job):
    i,k,c,j,a=job
    if ex.env is None or ex.env.obj!=i:
        if ex.env:ex.env.camera.close()
        ex.env=MultiWrist(i);ex.env.gains=[1.,1.,12.];ex.env.shift=np.zeros(3);ex.env.v=np.zeros(18)
    ex.env.v[10:14]=a[21:]
    r=run((i,k,c,j,a[:21]))
    r['params']=a.tolist()
    return r
def batch13(pool,s,jobs):
    out=[]
    with open(s+'.jsonl','w') as f:
        for n,r in enumerate(pool.imap(rollout,jobs),1):
            out.append(r);print(json.dumps(r),file=f,flush=True)
            if n%24==0 or n==len(jobs):print(s,n,'/',len(jobs),'  passed',sum(x['passed'] for x in out))
    return out
def rank(g):
    return sum(r['passed'] for r in g),sum(r['reward'] for r in g),sum(r['opposed_ms'] for r in g)
def save(name,x):
    Path('current.tmp').write_text(json.dumps(x));Path('current.tmp').replace(name+'.json')
if __name__=='__main__':
    rng=np.random.default_rng(1313)
    with mp.get_context('spawn').Pool(9) as pool:
        elite={}
        for ep in range(3):
            jobs=[]
            for i in (39,40):
                seeds=[np.r_[a,np.zeros(4)] for a in [*base,*candidates(9 if i==39 else 7)]]
                for j in range(48):
                    a=(seeds[j%len(seeds)] if not ep else np.array(elite[str(i)][j%8])).copy()
                    if ep or j>=14:
                        sc=.72**ep
                        a[:7]+=rng.normal(0,.17*sc,7)
                        a[10:13]+=rng.normal(0,[18,9,7])*sc
                        if not ep:a[10]=rng.choice([0,45,90,135,180,225,270,315])
                        a[11]=np.clip(a[11],0,90)
                        a[13:16]+=rng.normal(0,.003*sc,3)
                        a[17:20]+=rng.normal(0,[6,1,.45])*sc
                        a[21:]+=rng.normal(0,.08*sc,4)
                    jobs.append((i,j,scenes(i,133000+ep*100+j*3,9)[(j+ep)%9],j,a))
            rows=batch13(pool,'search'+str(ep),jobs)
            for i in (39,40):
                g=sorted([x for x in rows if x['obj']==i],key=lambda x:rank([x]),reverse=True)
                elite[str(i)]=[x['params'] for x in g[:8]]
            save('shortlist',elite)
        jobs=[(i,k,c,j,np.array(a)) for i in (39,40) for k,c in enumerate(scenes(i,134000,9)) for j,a in enumerate(elite[str(i)])]
        rows=batch13(pool,'screen',jobs)
        plans={}
        for i in (39,40):
            g=[x for x in rows if x['obj']==i]
            order=sorted(range(8),key=lambda j:rank(g[j::8]),reverse=True)
            plans[str(i)]=[elite[str(i)][j] for j in order[:4]]
        save('plans',plans)
        for label,seed,n in [('train',135000,18),('valid',135500,9),('test',136000,18)]:
            jobs=[]
            for i in (39,40):
                acts=[np.array(a) for a in plans[str(i)]]
                if label=='test':
                    acts.extend(np.r_[a,np.zeros(4)] for a in candidates(int(lib.nearest(no.geom_feature(i))[0])))
                for k,c in enumerate(scenes(i,seed,n)):
                    jobs.extend((i,k,c,j,a) for j,a in enumerate(acts))
            batch13(pool,label,jobs)
