import csv,numpy as np
rows=list(csv.DictReader(open('pairs.csv')))
names=['MLP','MLP-JEPA','GRU','GRU-JEPA']
keys=['gap_mae','endpoint_mae','optimal','regret','noisy_acc']
data=np.array([[[float(r[k]) for k in keys] for r in rows if r['model']==n] for n in names]).reshape(4,3,120,5)
d=np.load('data.npz')
f=d['force'][601:]
p=d['position'][601:,:,:,-1]
gap=p[:,:,0]-p[:,:,1]
assert not np.all(abs(f-f[:,[-1]]).argmax(1)==abs(gap).argmax(1))
pred=np.load('predictions.npz')
for i,n in enumerate(names):
    for j,s in enumerate([2701,2702,2703]):
        y=pred[f'{n}_{s}']
        assert np.allclose(abs(y[:,:,0]-y[:,:,1]-gap).mean(1),data[i,j,:,0])
    print(n,data[i].mean((0,1)),np.rint(data[i,:,:,2].sum(1)))
idx=np.random.default_rng(414).integers(120,size=(10000,120))
diff=data[1::2]-data[::2]
with open('effects.csv','w') as file:
    w=csv.writer(file)
    w.writerow(['contrast','metric','2701','2702','2703','mean','pair_lo','pair_hi'])
    for n,v in zip(['MLP+JEPA minus MLP','GRU+JEPA minus GRU','interaction GRU minus MLP'],[*diff,diff[1]-diff[0]]):
        for k,key in enumerate(keys):
            a=v[:,:,k]
            ci=np.percentile(a.mean(0)[idx].mean(1),[2.5,97.5])
            w.writerow([n,key,*a.mean(1),a.mean(),*ci])
            if k<3:print(n,key,a.mean(1),a.mean(),ci)
# Matched controls. The nearest neighbour uses the same observed history only.
x=d['history'].reshape(721,-1)
scale=x[1:601].std(0)
dist=np.linalg.norm((x[601:,None]-x[None,1:601])/scale,axis=2)
tr=d['position'][1:601,:,:,-1]
nn_gap=(tr[:,:,0]-tr[:,:,1])[dist.argmin(1)]
cost=.1*(f-f[:,[-1]])**2
methods={'fixed5':np.eye(10)[[8]*120],'farthest':f-f[:,[-1]],'nearest':nn_gap,'oracle':gap}
methods.update({n:y[:,:,0]-y[:,:,1] for n,y in pred.items()})
with open('policies.csv','w') as file:
    w=csv.writer(file)
    w.writerow(['method','cost_weight','optimal','regret_mm','gap_mm','limit_rate','within_1mm'])
    for n,y in methods.items():
        for coefficient in (0,.1):
            penalty=coefficient*(f-f[:,[-1]])**2
            j=(abs(y)-penalty).argmax(1) if n not in ('fixed5','farthest') else abs(y).argmax(1)
            ix=(np.arange(120),j)
            utility=abs(gap)-penalty
            r=utility.max(1)-utility[ix]
            w.writerow([n,coefficient,(r<1e-8).mean(),r.mean(),abs(gap[ix]).mean(),(d['peak'][601:][ix]>118).any(1).mean(),(r<=1).mean()])
