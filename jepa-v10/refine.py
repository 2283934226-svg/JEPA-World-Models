from search import *
import json
if __name__=='__main__':
    rng=np.random.default_rng(2003)
    cur=json.load(open('policy.json'))     # round-1 winners {front,middle,near} -> 18-dim
    v9=json.load(open('policy_v9.json'))   # V9 winners {front,middle,near} -> 17-dim
    names=['front','middle','near']
    # Candidate pool: round-1 winner + V9 winner (V9 grip restored to .008).
    cand={name:[np.array(cur[name]),np.r_[v9[name],.008]] for name in names}
    sd=np.array([3,3,2,3,3,3,.05,.07,.05,.05,.09,.09,.08,.08,6,1,.8,.005])
    with mp.get_context('spawn').Pool(8,initializer=init) as pool:
        # 1) pick the better of round-1 vs V9 on held-out validation scenes.
        policy={}
        for name in names:
            opts=cand[name]
            val=batch(pool,'pick'+name,[(scene(92200,k),v) for v in opts for k in range(6)])
            policy[name]=opts[max(range(len(opts)),key=lambda j:sum(map(quality,val[6*j:6*j+6])))].tolist()
        save(policy)
        # 2) local refinement around each winner; the winner stays protected.
        elite={name:[{'v':policy[name]} for _ in range(5)] for name in names}
        for ep in range(2):
            jobs=[]
            for k in range(36):
                for name,lo,hi in zip(names,[50,-10,23],[80,10,48]):
                    if k==0:
                        v=policy[name].copy()
                    else:
                        v=np.array(elite[name][k%5]['v'])
                        v=rng.normal(v,sd*.7**ep)
                    v[0]=np.clip(v[0],lo,hi)
                    v[17]=np.clip(v[17],0.,.02)
                    jobs.append((scene(92500+ep*100,k),v))
            rows=batch(pool,'refine'+str(ep),jobs)
            for h,name in enumerate(names):
                rows_h=rows[h::3]
                # keep the protected winner in the elite even if not drawn above
                elite[name]=sorted(rows_h,key=quality,reverse=True)[:5]
        # 3) final validation across the elite (including winner), then test.
        for name in names:
            opts=[x['v'] for x in elite[name]]
            val=batch(pool,'refval'+name,[(scene(92300,k),v) for v in opts for k in range(4)])
            policy[name]=opts[max(range(len(opts)),key=lambda j:sum(map(quality,val[4*j:4*j+4])))]
        save(policy)
        plans=[policy['front'],policy['middle'],policy['near'],np.r_[np.zeros(17),.008],
               np.r_[v9['front'],.008],np.r_[v9['middle'],.008],np.r_[v9['near'],.008]]
        batch(pool,'test',[(scene(93600,k),v) for k in range(15) for v in plans])
        print('Refine complete | paired test: 15 scenes x 7 plans')
