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
    return (100*r.get('passed',0)+10*(r.get('both_placed',0) and r.get('both_carry',0)>=880)
            + r.get('both_air',0)/1000 + r.get('both_contact',0)/500
            + min(r.get('opposed_ms',0), r.get('opposed2',0))/1000
            - .8*(r.get('reason')=='penetration limit') - .03*min(12, r.get('max_relative_slip_mm',0)))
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
    rng=np.random.default_rng(1003)
    sd=np.array([6,2.4,2,5,4,4,.065,.09,.055,.064,.095,.092,.09,.08,10,1.2,.6,.004])
    # Warm start from the V9 winners, with the fingers opened to wrap the 20 mm
    # two-stick bundle and a searchable squeeze strength.
    v9=json.load(open('policy_v9.json'))
    warm={name:np.r_[v9[name],.008] for name in ['front','middle','near']}
    for name,common,thumb in zip(['front','middle','near'],[-.15,-.20,-.12],[-.03,-.04,-.02]):
        warm[name][9]+=common     # common bend: less flexion -> fingers wrap both sticks
        warm[name][6]+=thumb      # thumb base opens slightly around the bundle
        warm[name][17]=.012       # stronger squeeze
        # thumb + index + middle pinch: press with index/middle, relax ring/pinky.
        warm[name][10]+=.04
        warm[name][11]+=.04
        warm[name][12]-=.04
        warm[name][13]-=.04
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        policy={};elite={}
        names=['front','middle','near']
        for ep in range(3):
            jobs=[]
            for k in range(36):
                for name,x,lo,hi in zip(names,[64,0,36],[50,-10,23],[80,10,48]):
                    if ep==0:
                        v=warm[name].copy()
                        if k:v=rng.normal(v,sd)
                    else:
                        v=np.array(elite[name][k%5]['v'])
                        if k:v=rng.normal(v,sd*.66**ep)
                    v[0]=np.clip(v[0],lo,hi)
                    v[17]=np.clip(v[17],0.,.02)
                    jobs.append((scene(91400+ep*100,k),v))
            rows=batch(pool,'search'+str(ep),jobs)
            for h,name in enumerate(names):
                elite[name]=sorted(rows[h::3],key=quality,reverse=True)[:5]
                policy[name]=elite[name][0]['v']
            save(policy)
        for name in names:
            opts=[x['v'] for x in elite[name]]
            val=batch(pool,'valid'+name,[(scene(92000,k),v) for v in opts for k in range(4)])
            policy[name]=opts[max(range(5),key=lambda j:sum(map(quality,val[4*j:4*j+4])))]
        save(policy)
        plans=[policy['front'],policy['middle'],policy['near'],np.r_[np.zeros(17),.008],
               np.r_[v9['front'],.008],np.r_[v9['middle'],.008],np.r_[v9['near'],.008]]
        batch(pool,'test',[(scene(93600,k),v) for k in range(15) for v in plans])
        print('Training complete | paired test: 15 scenes x 7 plans')
