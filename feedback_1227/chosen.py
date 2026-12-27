from distances import *
t.set_num_threads(1)
stats=[];detail=[]
with t.inference_mode():
    for split in ['old','new']:
        imgs=np.load(split+'.npy')
        candidates=list(map(json.loads,open(split+'.jsonl')))
        rows=list(map(json.loads,open('closed_'+split+'.jsonl')))
        for seed in SEEDS:
            m,_=load(seed,'random')
            z=m.encode({'pixels':pixels(imgs)[:,None]})['emb']
            g=m.encode({'pixels':pixels(np.stack([goal(im) for im in imgs]))[:,None]})['emb'][:,0]
            for mode in ['visual','feedback']:
                sub=[r for r in rows if r['train_seed']==seed and r['mode']==mode]
                u=[]
                for r in sub:
                    choices=encode([candidates[r['ix']*4+j]['a'] for j in r['order']])
                    act=expand(t.tensor(r['plans'][0])[None],0,choices)
                    assert np.allclose(act[0,0,4:26].numpy(),feature(r['a']))
                    u.append(act)
                pred=m.predict_prefix(z,t.cat(u),last_only=True)[:,0]
                d=(pred-g).square().sum(1).numpy()
                y=np.array([r['passed'] for r in sub],bool)
                if mode=='visual':anchor=d.copy()
                else:assert np.allclose(d,anchor)
                stat=dict(split=split,seed=seed,mode=mode,n=len(d),spearman=metric(d,y),auc=auc(d,y),median_pass=float(np.median(d[y])),median_fail=float(np.median(d[~y])))
                print(stat);stats.append(stat)
                for r,v in zip(sub,d):detail.append(dict(split=split,seed=seed,mode=mode,ix=r['ix'],shape=r['shape'],initial_distance=float(v),passed=int(r['passed'])))
save('chosen_summary',stats);save('chosen_trials',detail)
