from control import *
import itertools,csv
def save(p,rows):
    with open(p+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def auc(d,y):
    pos=d[y];neg=d[~y]
    if not len(pos)*len(neg):return np.nan
    return ((pos[:,None]<neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))
def metric(d,y):
    # Spearman with a binary outcome, tie-aware average ranks.
    _,inv,c=np.unique(d.flatten(),return_inverse=True,return_counts=True)
    ranks=(np.cumsum(c)-.5*c)[inv]
    return np.corrcoef(ranks.ravel(),y.flatten())[0,1]
def report(d,split,arm,seed,schedule):
    chosen=d.argmin(1)
    a=np.array([auc(z,label) for z,label in zip(d,y)])
    idx=np.random.default_rng(176).integers(8,size=(5000,8))
    sampled=a.reshape(9,8)[:,idx]
    den=np.isfinite(sampled).sum(axis=(0,2))
    boot=np.nansum(sampled,axis=(0,2))/np.maximum(1,den)
    lo,hi=np.percentile(boot[den>0],[2.5,97.5])
    record=dict(split=split,arm=arm,seed=seed,order=schedule,wins=int(y[np.arange(72),chosen].sum()),spearman=metric(d,y),auc=auc(d,y),mixed=int(np.isfinite(a).sum()),paired_auc=float(np.nanmean(a)),low=lo,high=hi)
    summary.append(record);print(split,arm,seed,schedule,record['wins'],round(record['spearman'],3),round(record['auc'],3),round(record['paired_auc'],3))
    for i,dist in enumerate(d):
        for j,v in enumerate(dist):
            details.append(dict(split=split,arm=arm,seed=seed,order=schedule,ix=i,shape=raw[4*i]['shape'],action=j,distance=float(v),passed=int(y[i,j]),chosen=int(chosen[i]==j)))
@t.inference_mode()
def score(m):
    # Every physical action is evaluated with every slot embedding.
    a=t.zeros(72,4,4,3,28)
    a[:,:,:,0,:4]=t.eye(4)[None,None]
    a[:,:,:,0,4:26]=t.tensor(np.stack([feature(r['a']) for r in raw])).view(72,4,1,22)
    info={k:v[:,None,None].expand(-1,16,-1,-1,-1,-1) for k,v in [('pixels',pixels(imgs)),('goal',pixels(np.stack([goal(x) for x in imgs])))]}
    return m.get_cost(info,a.view(72,16,3,28)).reshape(72,4,4).numpy()
if __name__=='__main__':
    t.set_num_threads(2);summary=[];details=[];changes=[]
    for split in ['old','new']:
        raw=list(map(json.loads,open(split+'.jsonl')))
        imgs=np.load(split+'.npy')
        y=np.array([r['passed'] for r in raw],bool).reshape(72,4)
        assert all(r['j']==k%4 and r['steps']==[[0,0],[0,0]] for k,r in enumerate(raw))
        with open('../robustness_1227/scores_'+split+'.csv') as f:
            prior=[r for r in csv.DictReader(f) if r['mode']=='normal' and r['method']=='JEPA']
        for s in SEEDS:
            b=np.array([[-float(v) for v in r['scores'].split()] for r in prior if int(r['seed'])==s])
            assert b.shape==(72,4)
            report(b,split,'previous_slot_only',s,'native')
            for arm in ['fixed','random']:
                m,_=load(s,arm);d=score(m)
                # perm lists the candidate at each slot
                orders=np.array(list(itertools.permutations(range(4))))
                matrix=d[:,np.arange(4),orders.argsort(1)]
                native=matrix[:,0]
                perm=np.stack([np.random.default_rng(80100+i).permutation(4) for i in range(72)])
                random=d[np.arange(72)[:,None],np.arange(4)[None],perm.argsort(1)]
                for z,tag in [(native,'native'),(random,'shuffled'),(d.mean(2),'slot_mean')]:report(z,split,arm,s,tag)
                choices=matrix.argmin(2)
                wins=y[np.arange(72)[:,None],choices].sum(0)
                changes.append(dict(split=split,arm=arm,seed=s,all24_avg_wins=float(wins.mean()),stable_all24=int((choices==choices[:,:1]).all(1).sum()),changed_fraction=float((choices[:,1:]!=choices[:,:1]).mean()),slot_range=float(np.ptp(d,axis=2).mean()),action_range=float(np.ptp(d.mean(2),axis=1).mean())))
    save('distance_summary',summary);save('distance_trials',details);save('order_effect',changes)
