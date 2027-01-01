from score import *
from infer5 import network,prev,t,train_inputs,data,scale
from physics import group as basegroup
from itertools import combinations
import inspect
# Independent contact detection at every step, without nefc screening.
src=inspect.getsource(group).replace('def group','def alternative').replace('and d.nefc>1','')
exec(src)
for n in (0,1,34,89,302,451,1204,1991,2222,3199):
    row,pos=alternative(n,True)
    for key,v in zip(['params','f',None,'resp','y','active','peak'],row):
        if key:np.testing.assert_array_equal(d[key][n],v)
    if n==34:np.testing.assert_array_equal(pos,np.load('example.npy'))
    _,p,_,_=basegroup((42510,n))
    np.testing.assert_allclose(p[:,280:].reshape(2,2,10,160),pos[0],atol=1e-9,rtol=0)
    np.testing.assert_allclose((p[:,239:280:20]-p[:,159,None]).reshape(2,2,3).transpose(0,2,1),row[3],atol=1e-9,rtol=0)
print('10 sampled groups passed independent contact scan, history pilot and anchor checks')
assert not set(levels[1:])&set(np.load(prev/'train.npz')['limits'])
res=dict(np.load('decisions.npz'));stats=np.load(prev/'stats.npy')
tr=data('train');ztrain=scale(train_inputs()[0],stats)[:,:,1,:]
bank=np.load(prev/'train.npz')['y'][:,:,:,:,-1,:].transpose(1,0,2,3,4).reshape(3,1200,10,2)
rows=list(csv.DictReader(open('seeds.csv')))
met=list(csv.DictReader(open('action_seeds.csv')))
for si,s in enumerate(seeds):
    for mi,m in enumerate(models[:-1]):
        pred=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        for l,lim in enumerate(levels[1:]):
            n,w,b=34+l,l%2,l+2
            e=np.random.default_rng([42511,s,n]).normal(0,.25,(2,8,3,2))[w,b]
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
            order=d['f'].argsort(1)[:,None,None,:]
            val=np.take_along_axis(gap(pred[:,l]),order,axis=-1)
            ids=np.take_along_axis(order,val.argmax(-1)[...,None],axis=-1)[...,0]
            np.testing.assert_array_equal(ids,res['choice'][mi,si,:,l])
            v=g[:,l].max(-1,keepdims=True)-np.take_along_axis(g[:,l],ids,axis=-1)
            np.testing.assert_allclose(v,res['loss'][mi,si,:,l])
            for method in methods:
                vals=[v[labels[method][:,l]==k] for k in a[method+'_cells']]
                r=next(q for q in rows if (q['method'],q['limit'],q['model'],q['seed'])==(method,str(lim),m,str(s)))
                np.testing.assert_allclose([np.mean([x.mean() for x in vals]),np.mean([(x<1e-8).mean() for x in vals])],[float(r['L']),float(r['hit'])],atol=1e-10,rtol=0)
            if si==0:
                sums=[]
                for u,h in combinations(range(10),2):
                    x=d['y'][:,l+1,:,u]-d['y'][:,l+1,:,h]
                    y=pred[:,l,:,:,u]-pred[:,l,:,:,h]
                    dot=(x[:,:,None]*y).sum(-1)
                    norms=np.hypot(x[...,0],x[...,1])[:,:,None]*np.hypot(y[...,0],y[...,1])
                    sums.append((a['CR'][:,l]*(dot/(norms+1e-12)).mean(-1)).sum())
                row=next(q for q in met if (q['method'],q['limit'],q['model'],q['seed'],q['part'])==('CR',str(lim),m,str(s),'all'))
                np.testing.assert_allclose(float(row['cos_mean']),np.mean(sums),atol=1e-10,rtol=0)
        print(m,s,'OK')
print('Verified 450 individual endpoint predictions, all 2,304,000 model choices and losses, all strata means, 2701 direction metrics')
