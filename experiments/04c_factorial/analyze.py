import csv,numpy as np
rows=list(csv.DictReader(open('pairs.csv')))
names=['MLP','MLP-JEPA','GRU','GRU-JEPA']
keys=['gap_mae','endpoint_mae','optimal','regret','noisy_acc']
data=np.array([[[float(r[k]) for k in keys] for r in rows if r['model']==n] for n in names]).reshape(4,3,120,5)
d=np.load('../04b_active/pairs.npz')
f=d['force'][601:]
p=d['offsets_mm'][601:,:,:,-1]
gap=p[:,:,0]-p[:,:,1]
assert np.all(abs(f-f[:,[-1]]).argmax(1)==abs(gap).argmax(1))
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
