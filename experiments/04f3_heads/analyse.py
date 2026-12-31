from heads import *
def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
n=200
W=np.random.default_rng(42330).multinomial(n,np.full(n,1/n),10000)/n
def ci(a):
    assert a.shape==(200,)
    return np.percentile(W@a,[2.5,97.5])
F=data('dev')['f']
raw=np.load('mechanics.npz')
np.testing.assert_array_equal(F,raw['force'])
x=raw['pos'].reshape(n,2,2,2,10,160)
active=raw['active'].reshape(x.shape)
gaps=abs(x[:,:,:,0,:,-1]-x[:,:,:,1,:,-1])
y=truth('dev')[:,:,:,-1]
np.testing.assert_allclose(gaps[:,0],abs(y[...,0]-y[...,1]),rtol=0,atol=1e-7)
gaps[:,0]=abs(y[...,0]-y[...,1])
R=gaps.max(-1,keepdims=True)-gaps
opt=R<1e-8
conf=~opt.all(2).any(-1)
assert conf[:,0].sum()==59
changed=~opt.all(1).any(-1)
physics=[]
for l,lim in enumerate([118,300]):
    a=active[:,l].any(-1)
    physics.append(dict(limit=lim,conflict=conf[:,l].sum(),active_groups=a.any((1,2,3)).sum(),
                        active_tracks=a.sum(),exceed_groups=(x[:,l].max((1,2,3,4))>lim).sum(),
                        max_pos=x[:,l].max(),five_N_optimal=opt[:,l,:,8].mean(),
                        five_N_L=R[:,l,:,8].mean(),avg_max_gap=gaps[:,l].max(-1).mean()))
save('physics',physics)
physdiff=[]
def pdiff(k,a):
    low,high=ci(a)
    physdiff.append(dict(metric=k,mean=a.mean(),lo=low,hi=high))
pdiff('conflict_118_minus_300',conf[:,0].astype(float)-conf[:,1])
pdiff('changed_optimum',changed.mean(-1))
pdiff('fixed_5N_L_118_minus_300',(R[:,0,:,8]-R[:,1,:,8]).mean(-1))
save('physics_pairs',[dict(group=i,conflict118=int(conf[i,0]),conflict300=int(conf[i,1]),changed_worlds=int(changed[i].sum()),active118=int(active[i,0].any()),active300=int(active[i,1].any())) for i in range(n)])
def eval_one(score,l):
    gap=gaps[:,l];r=R[:,l];sel=conf[:,l]
    top=np.where(score==score.max(-1,keepdims=True),F[:,None,None,:],np.inf).min(-1)
    j=np.argmax(F[:,None,None,:]==top[...,None],-1)
    idx=np.arange(n)[:,None,None]
    w=np.arange(2)[None,:,None]
    p=r[idx,w,j];sw=r[idx,w,j[:,::-1]]
    best=gap.argmax(-1)
    d=score[idx,w,np.arange(8)[None,None,:],best[:,0,None,None]]-score[idx,w,np.arange(8)[None,None,:],best[:,1,None,None]]
    v=d[:,0]-d[:,1]
    out=dict(L=p,U=sw-p,hit=p<1e-8,swap=j!=j[:,::-1],noise=j!=np.roll(j,1,-1),at5=top==5)
    vals={k:a.mean((1,2)) for k,a in out.items()}
    vals['direction']=np.where(sel,((v>1e-8)+.5*(abs(v)<=1e-8)).mean(-1),np.nan)
    return vals
seeds=[];summary=[];eff=[];mechan=[];paired={}
def avg(a):return np.nanmean(a) if np.isfinite(a).any() else ''
def effect(m,label,v):
    lo,hi=ci(v.mean(0))
    eff.append(dict(model=m,contrast=label,mean=v.mean(),lo=lo,hi=hi,**dict(zip(map(str,SEEDS),v.mean(1)))))
prior={row['model']:row for row in csv.DictReader(open(old/'summary.csv')) if row['arm']=='std'}
for m in [*MODELS,'10NN']:
    arms=['10NN'] if m=='10NN' else ['A','A1','B','C']
    S=[np.load(f'scores/{m}_{s}.npy') for s in SEEDS]
    pack={}
    for a,k in enumerate(arms):
        for l in ([0,1] if a==0 else [0]):
            rows=[eval_one(sc[a],l) for sc in S]
            q={key:np.stack([rr[key] for rr in rows]) for key in rows[0]}
            d=dict(model=m,head=k,**{key:avg(v) for key,v in q.items()})
            for key in ('L','U'):
                d[key+'_lo'],d[key+'_hi']=ci(q[key].mean(0))
            if l==0:
                summary.append(d);pack[k]=q
                for s,rr in zip(SEEDS,rows):
                    seeds.append(dict(model=m,head=k,seed=s,**{key:avg(v) for key,v in rr.items()}))
                if a==0:
                    for key,basekey in [('L','P'),('U','U'),('hit','hit'),('swap','swap_rate')]:
                        assert abs(d[key]-float(prior[m][basekey]))<1e-9
            if a==0:
                mechan.append(dict(limit=[118,300][l],**d))
                if l:pdiff(m+'_fixed_L_118_minus_300',(pack[k]['L']-q['L']).mean(0))
            paired.update({f'{m}_{k}_{l}_{key}':v for key,v in q.items()})
    if m!='10NN':
        for a,b in [('C','B'),('C','A'),('B','A'),('A1','A'),('B','A1'),('C','A1')]:
            for key,factor in [('U',1),('L',-1)]:
                effect(m,a+'_vs_'+b+'_'+key+'_gain',factor*(pack[a][key]-pack[b][key]))
        effect(m,'C_U',pack['C']['U'])
save('summary',summary);save('seeds',seeds);save('effects',eff);save('mechanical_scores',mechan);save('physics_effects',physdiff)
np.savez_compressed('paired.npz',**paired)
print('baseline and scores verified')
