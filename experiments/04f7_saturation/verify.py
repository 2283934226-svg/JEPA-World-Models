from study import *
from infer7 import network,prev,t,train_inputs,data,scale
from generate import group as simulate,levels
from physics import group as anchor
for n0 in (0,1,24,39,50,70,138,611,1700,3000,3199):
    row,p=simulate(n0,True)
    for key,val in zip(['params','f',None,'resp','y','active','peak','first'],row):
        if key:np.testing.assert_array_equal(d[key][n0],val)
    _,v,_,_=anchor((42710,n0))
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
            n,w,b=34+l,l%2,l+2
            e=np.random.default_rng([42711,s,n]).normal(0,.25,(2,8,3,2))[w,b]
            z=(np.sort(d['resp'][n,w]+e,axis=1).flatten()/20).astype(np.float32)
            x=np.r_[((z-stats[0])/stats[1]).astype('f').astype(float),1.5 if d['f'][n,-1]<=3 else -1.5,1]
            if m=='10NN':
                y=[]
                for epoch in range(36):
                    dist=((tr['x']-d['x'][n])**2).sum((1,2)).repeat(2)+((ztrain[epoch]-x)**2).sum(1)
                    for idx in dist.argsort()[:10]:
                        f=tr['f'][idx//2];order=f.argsort()
                        y.append(np.array([np.interp(d['f'][n],f[order],v[order]) for v in bank[l,idx].T]).T)
                ref=np.mean(y,axis=0)
            else:
                net=network(m)
                net.load_state_dict(t.load(prev/'weights'/f'{m}_{s}_true.pt',weights_only=True))
                net.double().eval()
                obs=t.from_numpy(np.r_[x,(lim-142)/24,1][None])
                with t.no_grad():
                    ref=np.array([20*net(t.from_numpy(d['x'][n:n+1]),t.tensor([[f-3]],dtype=t.float64),obs)[0].numpy()[0] for f in d['f'][n]])
            np.testing.assert_allclose(pred[n,l,w,b],ref,rtol=0,atol=1e-8)

        print(m,s,'single-input checks OK')

choices=np.load('decisions.npz')['choice']
truth2=np.ptp(d['y'][:,1:4],axis=-1)
contact=d['active'][:,1:4,:,-2]
assert np.array_equal(contact.ravel(),hit)
estimates=[]
for mi,m in enumerate(models):
    for j,s in enumerate(seeds):
        p=np.ptp(np.load(f'pred/{m}_{s}.npy'),axis=-1)
        order=np.argsort(d['f'],axis=1)[:,None,None,None,:]
        pick=np.take_along_axis(order,np.take_along_axis(p,order,axis=-1).argmax(-1)[...,None],axis=-1)[...,0]
        np.testing.assert_array_equal(pick.reshape(-1,8),choices[mi,j])
        err=p-truth2[:,:,:,None]
        bias=err[...,8]-err[...,7]
        row=next(r for r in table('scores') if r['model']==m and r['seed']==str(s) and r['zone']=='contact')
        np.testing.assert_allclose([bias[contact].mean(),(bias[contact]>0).mean()],[float(row[k]) for k in ['B','overB']],atol=1e-10)
        if m=='GRU-JEPA':estimates.append(bias.mean(-1))
        for t0 in [.05,.1,.2]:
            actual=np.diff(truth2[...,7:9],axis=-1)[...,0]
            actual_free=np.diff(np.ptp(d['y'][:,4,: ,7:9],axis=-1),axis=-1)[...,0]
            target=contact&(actual_free[:,None]>t0)
            y0=np.sign(actual)*(abs(actual)>t0)
            pv=np.diff(p[...,7:9],axis=-1)[...,0]
            y1=np.sign(pv)*(abs(pv)>t0)
            for kk,name in enumerate(labels):
                r=next(r for r in table('confusion') if r['model']==m and r['seed']==str(s) and r['zone']=='all' and float(r['threshold'])==t0 and r['actual']==name)
                counts=np.bincount(y1[target&(y0==kk-1)].ravel().astype(int)+1,minlength=3)
                np.testing.assert_allclose(counts/counts.sum(),[float(r[k]) for k in labels],atol=1e-12)
print('2,304,000 decisions, 450 one-action predictions and three thresholds verified')
rng=np.random.default_rng(42740);boot=[]
num=(np.mean(estimates,0)*contact).sum((1,2));den=contact.sum((1,2))
for _ in range(100):
    w=rng.multinomial(3200,np.ones(3200)/3200,size=100).astype(float)
    boot.extend((w@num)/(w@den))
r=next(r for r in table('effects') if r['zone']=='contact' and r['model']=='GRU-JEPA' and r['metric']=='B')
np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),[float(r['lo']),float(r['hi'])],atol=1e-10)
print('primary paired interval verified')
