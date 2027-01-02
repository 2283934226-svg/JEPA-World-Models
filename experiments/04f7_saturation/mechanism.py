"""Exploratory post hoc break-down by number of sliders reaching the limit."""
from study import *
k=(first>0).sum(-1)
assert not np.any(k[:,7]>k[:,8])
out=[]
db=np.load('metrics.npz');cols=list(db['cols']);X=db['X'].mean(1)
for a in range(3):
    for b in (1,2):
        z=hit&(k[:,7]==a)&(k[:,8]==b)
        if not z.any():continue
        row=dict(at45=a,at5=b,count=int(z.sum()),groups=groups(z),delta=delta[z].mean(),optimal5=best5[z].sum(),
                **{'actual_'+name:(tag(delta[z],.1)==i).sum() for i,name in enumerate(labels)})
        for j,m in enumerate(models):
            out.append(dict(**row,model=m,**{key:X[j,z,cols.index(key)].mean() for key in ['B','e5','step','overB','growth','plateau','reversal']}))
assert sum(r['count'] for r in out if r['model']=='GRU-JEPA')==hit.sum()
save('mechanism',out)
y=d['y'][:,1:4].reshape(N,10,2)
z=(k[:,7]==1)&(k[:,8]==1)
assert (first[z,7:9,0]>0).all()
assert (delta[z]<-.1).all()
save('single_contact',[dict(group=int(group[i]+1),world='AB'[i%2],limit=level[i],
    light45=y[i,7,0],heavy45=y[i,7,1],light5=y[i,8,0],heavy5=y[i,8,1],
    gap45=G[i,7],gap5=G[i,8],delta=delta[i],
    **{m:X[j,i,cols.index('step')] for j,m in enumerate(models)}) for i in np.flatnonzero(z)])
