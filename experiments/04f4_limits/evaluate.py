from fit import *
import csv
models=(*MODELS,'10NN')
def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def gap(y):return abs(y[...,0]-y[...,1])
d=np.load('dev.npz');assert list(d['limits'])==limits
T=d['y'][:,:,:,:,-1].transpose(1,0,2,3,4)
F=data('dev')['f'];G=gap(T)
reg=G.max(-1,keepdims=True)-G
changed=~((reg<1e-8)&(reg[0]<1e-8)).any(-1)
i,j=np.triu_indices(10,1)
active=d['active'].transpose(1,0,2,3)
touch=active[...,i]|active[...,j]
pools={'seen':[0,1,2],'unseen':[3,4,5],'interpolation':[3,4],**{str(l):[n] for n,l in enumerate(limits)}}
arms=['real','hidden','shuffled']
perm=np.array([np.roll(np.arange(6).reshape(2,3),k,axis=1).ravel() for k in (1,2)])
def conditions(m,s):
    q=np.load(f'pred/{m}_{s}.npz')
    y=q['real'];h=q['hidden']
    # All predictions refer to the same physical scene / measurement. Only metadata permutes.
    yield 'real',y
    yield 'hidden',np.broadcast_to(h,y.shape)
    yield 'shuffled',np.concatenate([y[p] for p in perm],axis=3)
def decision(y):
    sc=gap(y);fs=F[None,:,None,None,:]
    best=np.where(sc==sc.max(-1,keepdims=True),fs,np.inf).min(-1)
    k=(fs==best[...,None]).argmax(-1)
    return k,np.take_along_axis(reg,k,axis=-1)
def response(y):
    true=(T[...,j,:]-T[...,i,:])[:,:,:,None]
    norm=np.linalg.norm(true,axis=-1)
    pred=y[...,j,:]-y[...,i,:]
    p=np.linalg.norm(pred,axis=-1)
    ratio=p/np.where(norm>1e-8,norm,np.nan)
    cosine=np.where(norm>1e-8,(pred*true).sum(-1)/(p*norm+1e-12),np.nan)
    return ratio,cosine
def med(v):return np.nanmedian(v) if np.isfinite(v).any() else None
def report():
    rows=[];detail=[];raw={};con=[];groups=[]
    W=np.random.default_rng(42440).multinomial(200,np.ones(200)/200,size=10000)/200
    def interval(v):return np.percentile(W@v.mean(0),[2.5,97.5])
    for n,l in enumerate(limits):
        groups.append(dict(limit=l,active_worlds=active[n].any(-1).sum(),changed_vs_118=changed[n].sum(),
              five_N_loss=reg[n,:,:,8].mean(),five_N_hit=(reg[n,:,:,8]<1e-8).mean(),
              active_pairs=touch[n].sum(),all_pairs=touch[n].size))
    write('physical',groups)
    for m in models:
        for s in SEEDS:
            for cond,y in conditions(m,s):
                k,loss=decision(y);r,c=response(y)
                assert np.isfinite(loss).all()
                for domain,ids in pools.items():
                    v=loss[ids];a=r[ids];b=c[ids]
                    effect=np.broadcast_to(touch[ids,:,:,None],b.shape)
                    ch=changed[ids]
                    cell=dict(domain=domain,model=m,condition=cond)
                    result=dict(L=v.mean(),hit=(v<1e-8).mean(),mag=med(a),cosine=med(b),
                       mag_abs_err=med(abs(a-1)),cos_mean=np.nanmean(b),excluded=np.isnan(a).sum(),
                       cos_active=med(b[effect]),cos_inactive=med(b[~effect]),
                       mag_active=med(a[effect]),mag_inactive=med(a[~effect]),
                       cos_active_mean=np.nanmean(b[effect]) if effect.any() else None,
                       L_changed=v[ch].mean() if ch.any() else None,
                       L_same=v[~ch].mean() if (~ch).any() else None)
                    detail.append(dict(**cell,seed=s,**result))
                    raw.setdefault((m,cond,domain),[]).append(v.mean((0,2,3)))
        print('evaluated',m,flush=True)
    write('seeds',detail)
    raw={k:np.stack(v) for k,v in raw.items()}
    np.savez_compressed('paired.npz',**{'_'.join(k):v for k,v in raw.items()})
    for domain in pools:
        for m in models:
            for cond in arms:
                sub=[q for q in detail if q['model']==m and q['domain']==domain and q['condition']==cond]
                r={k:np.mean([q[k] for q in sub]) if sub[0][k]!=None else '' for k in result}
                lo,hi=interval(raw[m,cond,domain])
                rows.append(dict(domain=domain,model=m,condition=cond,**r,L_lo=lo,L_hi=hi))
            def diff(label,v):
                lo,hi=interval(v)
                con.append(dict(domain=domain,model=m,contrast=label,mean=v.mean(),lo=lo,hi=hi,**dict(zip(map(str,SEEDS),v.mean(1)))))
            for cond in arms[1:]:
                diff(cond+'_minus_real',raw[m,cond,domain]-raw[m,'real',domain])
            if m.endswith('-JEPA'):
                diff('plain_minus_JEPA',raw[m[:-5],'real',domain]-raw[m,'real',domain])
            diff('5N_minus_real',reg[pools[domain],:,:,8].mean((0,2))[None]-raw[m,'real',domain])
    write('summary',rows);write('effects',con)
if __name__=='__main__':report()
