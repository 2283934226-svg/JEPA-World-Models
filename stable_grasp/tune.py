from motion import *
IDS=(37,38,39,40)
zero=[[0.,0.],[0.,0.]]
def trial(t):
    i,p,j,a,g,k=t
    e=setup(i);c=scenes(i,g,9)[k];e.prepare(c)
    r=run(e,c,j,zero,pose=a)
    return dict(i=i,p=p,j=int(j),a=list(a),g=g,k=k,first=e.servo.first,**{s:r.get(s) for s in ('passed','reason','airborne_ms','max_overlap_mm','max_relative_slip_mm','placement_error_mm')})
def score(r):
    return 100*int(r['passed'])+min(10,(r['airborne_ms'] or 0)/100)+sum(v is not None for v in r['first'])-min(2,r['max_overlap_mm'])
def rank(rows,i):
    return sorted(set(x['p'] for x in rows if x['i']==i),key=lambda p:(-sum(score(x) for x in rows if x['p']==p and x['i']==i),p))
def perturb(rng,j,a):
    b=a.copy()
    b[10:13]+=rng.normal(size=3)*[10,4,6]
    b[13:16]+=rng.normal(size=3)*[.003,.003,.004]
    b[3:7]+=rng.normal(size=4)*.1
    return (j if rng.random()<.75 else int(rng.integers(6))*4+j%4,b)
if __name__=='__main__':
    rng=np.random.default_rng(4409)
    poses={i:list(enumerate(expand.menu(i)))+[(j,expand.menu(40)[j]) for j in (7,15,5,0,3,11,19,23)] for i in IDS}
    with mp.get_context('spawn').Pool(11,initializer=lab.init) as pool,open('calibration.jsonl','w') as f:
        for stage in range(3):
            jobs=[]
            for i in IDS:
                if stage==0:ids=range(32)
                if stage==1:
                    best=rank(rows,i)[:6]
                    poses[i]+= [perturb(rng,*poses[i][best[q%6]]) for q in range(36)]
                    ids=range(32,68)
                if stage==2:ids=rank(allrows,i)[:7]
                jobs.extend((i,p,*poses[i][p],511832+stage//2,k) for p in ids for k in ([3,7] if stage<2 else [0,2,4,6,8]))
            rows=[]
            for x in pool.imap(trial,jobs):
                rows.append(x);print(json.dumps(x,default=float),file=f,flush=True)
                if len(rows)%8==0:status(f'Pose search {stage+1}/3  {len(rows)}/{len(jobs)} | Cyan thumb / Yellow fingers | Q close')
            if stage==0:allrows=rows.copy()
            else:allrows+=rows
        json.dump({i:[dict(p=p,j=poses[i][p][0],a=poses[i][p][1].tolist()) for p in [0,rank(rows,i)[0]]] for i in IDS},open('poses.json','w'),indent=2)
