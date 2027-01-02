from analysis8 import *
from infer8 import network,prev,t,train_inputs,data,scale
from generate import group as simulate,levels
from physics import group as anchor
for n0 in (0,1,24,39,50,70,138,611,1700,3000,3199):
    row,p=simulate(n0,True)
    for key,val in zip(['params','f',None,'resp','y','active','peak','first','tail','velocity','origin'],row):
        if key:np.testing.assert_array_equal(d[key][n0],val)
    _,v,_,_=anchor((42810,n0))
    np.testing.assert_allclose(v[:,280:].reshape(2,2,10,160),p[0],rtol=0,atol=1e-9)
    np.testing.assert_allclose((v[:,239:280:20]-v[:,159,None]).reshape(2,2,3).transpose(0,2,1),row[3],atol=1e-9)
    # MuJoCo constraints activate using the previous step's position.
    over=p[...,:-1]>np.array(levels)[:,None,None,None,None]
    start=np.where(over.any(-1),over.argmax(-1)+2,0)
    np.testing.assert_array_equal(start.transpose(0,1,3,2),row[7])
print('11 groups passed replay, anchor, probe and joint activation checks')
levels=levels[:4]
stats=np.load(prev/'stats.npy')
tr=data('train');ztrain=scale(train_inputs()[0],stats)[:,:,1,:]
bank=np.load(prev/'train.npz')['y'][:,:,:,:,-1,:].transpose(1,0,2,3,4).reshape(3,1200,10,2)

for si,s in enumerate(seeds):
    for mi,m in enumerate(models):
        pred=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        for l,lim in enumerate(levels[1:]):
            n,w,b=0,l%2,l+2
            e=np.random.default_rng([42811,s,n]).normal(0,.25,(2,8,3,2))[w,b]
            z=(np.sort(d['resp'][n,w]+e,axis=1).flatten()/20).astype(np.float32)
            x=np.r_[((z-stats[0])/stats[1]).astype('f').astype(float),1.5 if d['f'][n,-1]<=3 else -1.5,1]
            if m=='10NN':
                refs=[]
                for epoch in range(36):
                    dist=((tr['x']-d['x'][n])**2).sum((1,2)).repeat(2)+((ztrain[epoch]-x)**2).sum(1)
                    for idx in dist.argsort()[:10]:
                        f=tr['f'][idx//2];order=f.argsort()
                        refs.append(np.array([np.interp(d['f'][n],f[order],v[order]) for v in bank[l,idx].T]).T)
                ref=np.mean(refs,axis=0)
            else:
                net=network(m)
                net.load_state_dict(t.load(prev/'weights'/f'{m}_{s}_true.pt',weights_only=True))
                net.double().eval()
                obs=t.from_numpy(np.r_[x,(lim-142)/24,1][None])
                with t.no_grad():
                    ref=np.array([20*net(t.from_numpy(d['x'][n:n+1]),t.tensor([[f-3]],dtype=t.float64),obs)[0].numpy()[0] for f in d['f'][n]])
            np.testing.assert_allclose(pred[n,l,w,b],ref,rtol=0,atol=1e-8)

        print(m,s,'single-input checks OK')

# Rebuild group membership, compare raw endpoints with per-draw interventions.
trm=np.load('../04f_probe/train/raw.npz')['params'].reshape(600,2,2,2)
assert np.all(trm[:,:,0,0]<trm[:,:,1,0])
Q=d['first'][:,1:4,: ,7:9]
mask=(Q[...,0].min(-1)>0)&(Q[...,1].max(-1)==0)
np.testing.assert_array_equal(main,mask.ravel())
base=d['y'][:,1:4,: ,7:9][mask]
truth=np.diff(np.ptp(base,axis=-1),axis=1)
assert np.all(truth<-.1)
ordering=np.load('single.npz')
np.testing.assert_array_equal(ordering['idx'],np.flatnonzero(mask))
rows={(r['model'],r['seed']):r for r in read('scores') if r['zone']=='single'}
effects=read('effects')
for mi,m in enumerate(models):
    contrast=[]
    for j,s in enumerate(seeds):
        pred=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[mask][:,:,7:9]
        np.testing.assert_array_equal(pred,ordering['pred'][mi,j])
        delta=np.diff(pred-base[:,None],axis=2).squeeze(2)
        ref=dict(L=delta[:,:,0].mean(),H=-delta[:,:,1].mean())
        contrast.append(delta.sum(-1).mean(1))
        for code,idx in [('',None),('fixL_',0),('fixH_',1)]:
            a=pred.copy()
            if idx is not None:a[...,idx]=base[:,None,:,idx]
            gap=np.diff(np.ptp(a,axis=-1),axis=-1)[:,:,0]
            ref[code+'mae']=np.abs(gap-truth).mean()
            ref[code+'recall']=(gap<-.1).mean()
            if idx is None:ref['B']=(gap-truth).mean()
        for k,val in ref.items():
            np.testing.assert_allclose(val,float(rows[m,str(s)][k]),rtol=0,atol=1e-10)
    if m=='GRU-JEPA':
        ids=np.where(mask)[0]
        count=np.bincount(ids,minlength=3200)
        total=np.bincount(ids,weights=np.mean(contrast,axis=0),minlength=3200)
        rng=np.random.default_rng(42840)
        boot=[]
        for _ in range(100):
            w=rng.multinomial(3200,np.ones(3200)/3200,size=100).astype(float)
            boot.extend((w@total)/(w@count))
        r=next(x for x in effects if x['zone']=='single' and x['metric']=='contrast' and x['model']==m)
        np.testing.assert_allclose([total.sum()/count.sum(),*np.percentile(boot,[2.5,97.5])],
            [float(r[k]) for k in ['mean','lo','hi']],atol=1e-10,rtol=0)
print('Training identity, 450 single actions, all',mask.sum()*120,'main pairs, both replacements and primary interval verified')
