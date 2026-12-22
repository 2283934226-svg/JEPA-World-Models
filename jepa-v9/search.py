from wrist import *
def scene(seed,k):
    return (*cases(seed+k,[6],1)[0],2,10,[.5,.85,1.1][k%3])
def trial(t,c,v,title=None):
    t.v=np.array(v);t.shift=np.array([.0013263,-.0030063,-.0048492])
    t.gains=[.6,.45,6.]
    r=t.run7(c,0,title)
    for key in ['feedback','trace','joints','params']:r.pop(key)
    r['v']=t.v.tolist()
    return r
def init():
    global task
    task=Wrist(2)
def run(job):return trial(task,*job)
def quality(r):
    return 100*r['passed']+10*(r['both_placed'] and r['both_carry']>=880)+r['both_air']/1000+r['both_contact']/500+min(r['opposed_ms'],r.get('opposed2',0))/1000-.8*(r['reason']=='penetration limit')-.03*min(12,r['max_relative_slip_mm'])
def batch(pool,label,jobs):
    a=[]
    with open(label+'.jsonl','w') as f:
        for n,r in enumerate(pool.imap(run,jobs),1):
            a.append(r);print(json.dumps(r),file=f,flush=True)
            if n%16==0 or n==len(jobs):print(label,n,'/',len(jobs),'both airborne >350ms:',sum(x['both_air']>=350 for x in a))
    return a
def save(p):
    Path('next.json').write_text(json.dumps(p));Path('policy.tmp').write_text(json.dumps(p));Path('policy.tmp').replace('policy.json')
if __name__=='__main__':
    rng=np.random.default_rng(903)
    sd=np.array([6,2.4,2,5,4,4,.065,.09,.055,.064,.095,.092,.09,.08,10,1.2,.6])
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        policy={};elite={}
        for ep in range(3):
            jobs=[];names=['front','middle','near']
            for k in range(36):
                for name,x,lo,hi in zip(names,[64,0,36],[50,-10,23],[80,10,48]):
                    v=np.zeros(17);v[0]=x
                    if ep:v=np.array(elite[name][k%5]['v'])
                    if k or ep:v=rng.normal(v,sd*.66**ep)
                    v[0]=np.clip(v[0],lo,hi)
                    jobs.append((scene(90400+ep*100,k),v))
            rows=batch(pool,'search'+str(ep),jobs)
            for h,name in enumerate(names):
                elite[name]=sorted(rows[h::3]+elite.get(name,[]),key=quality,reverse=True)[:5]
                policy[name]=elite[name][0]['v']
            save(policy)
        for name in names:
            opts=[x['v'] for x in elite[name]]
            val=batch(pool,'valid'+name,[(scene(91500,k),v) for v in opts for k in range(4)])
            policy[name]=opts[max(range(5),key=lambda j:sum(map(quality,val[4*j:4*j+4])))]
        save(policy)
        batch(pool,'test',[(scene(92600,k),v) for k in range(15) for v in [policy['front'],policy['middle'],policy['near'],np.zeros(17)]])
        print('Training complete | paired test: 15 scenes x 4 plans')
