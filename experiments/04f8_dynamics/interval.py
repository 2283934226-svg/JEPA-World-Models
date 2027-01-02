"""Joint cluster bootstrap. Post hoc resting subsets labelled separately."""
from analysis8 import *
db=np.load('measures.npz')
X=db['values'];cols=list(db['columns'])
names=models+['MLP-JEPA minus MLP','GRU-JEPA minus GRU']
def compare(v):
    return np.concatenate((v,v[...,1:2]-v[...,0:1],v[...,3:4]-v[...,2:3]),-1)
blocks=[];desc=[]
def add(key,mask,metrics,pair=False):
    if counts(mask)['groups']<40:return
    ix=np.flatnonzero(mask)
    z=X[:,:,ix][:,:,:,[cols.index(k) for k in metrics]]
    if pair:
        np.testing.assert_array_equal(ix,A)
        z=z-X[:,:,D][:,:,:,[cols.index(k) for k in metrics]]
    v=z.mean(1).transpose(1,2,0).reshape(len(ix),-1)
    b=np.zeros((n,v.shape[1]+1))
    np.add.at(b,group[ix],np.column_stack((np.ones(len(ix)),v)))
    blocks.append(b);desc.append((key,counts(mask),metrics,compare(z.mean(2).transpose(1,2,0))))
terms='L H C B contrast light_d heavy_d delta light_mae heavy_mae mae fixL_mae fixH_mae fix_diff'.split()
for key in ['single','free','new','double','late','middle','128','152','180','tight','loose','hit5']:
    add(key,zones[key],terms if key=='single' else terms[:5]+['mae','fix_diff'])
add('single_reverse',main&rev,['reverse','fixL_rev','fixH_rev'])
add('double_plateau',both&flat,['plateau'])
add('tight_minus_loose',zones['tight'],terms,True)
rows=[]
for name,z in [('post_still',main&still[:,:,0].all(1)),('post_moving',main&~still[:,:,0].all(1))]:
    add(name,z,terms+['reverse'])
    for j,m in enumerate(models):
        rows.append(dict(zone=name,model=m,**counts(z),actual_L=diff(y[z,:,0]).mean(),actual_H=diff(y[z,:,1]).mean(),
                actual_gap=td[z].mean(),**dict(zip(cols,X[j][:,z].mean((0,1))))))
save('posthoc',rows)
arr=np.column_stack(blocks)
rng=np.random.default_rng(42840)
samples=[[] for _ in blocks]
for _ in range(40):
    weights=rng.multinomial(n,np.full(n,1/n),size=250).astype(float)
    a=weights@arr
    offset=0
    for j,m in enumerate(blocks):
        part=a[:,offset:offset+m.shape[1]];offset+=m.shape[1]
        assert (part[:,0]>0).all()
        samples[j].append(compare((part[:,1:]/part[:,[0]]).reshape(len(a),-1,5)))
out=[]
for j,(key,count,metrics,est) in enumerate(desc):
    lo,hi=np.quantile(np.concatenate(samples[j]),[.025,.975],axis=0)
    for k,metric in enumerate(metrics):
        for h,m in enumerate(names):
            mean=est[:,k,h].mean()
            out.append(dict(zone=key,metric=metric,model=m,**count,mean=mean,lo=lo[k,h],hi=hi[k,h],**dict(zip(map(str,seeds),est[:,k,h]))))
save('effects',out)
print('10,000 paired cluster resamples',len(out),'rows')
