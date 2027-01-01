"""Exploratory decomposition. No change to prespecified estimates."""
from score import *
v=np.load('decisions.npz')['loss'].mean(-1)
rows=[]
for tag in ('CR','same_rates','KR'):
    weights={'CR':{0:1/3,1:1/3,3:1/3},'same_rates':{0:1/3,1:1/3,3:1/6,5:1/6},'KR':{0:.25,1:.25,3:.25,5:.25}}[tag]
    label=labels['CR' if tag=='CR' else 'KR']
    for j,m in enumerate(models):
        tot=np.zeros(3)
        for k,b in weights.items():
            mask=label==k
            out=((v[j]*mask).sum((1,3))/mask.sum((0,2))).mean(1)
            rows.append(dict(method=tag,model=m,cell=k,mass=b,L=out.mean(),**dict(zip(map(str,seeds),out))))
            tot+=b*out
        rows.append(dict(method=tag,model=m,cell='avg',mass=1,L=tot.mean(),**dict(zip(map(str,seeds),tot))))
        if tag!='same_rates':np.testing.assert_allclose(tot,(v[j]*a[tag]).sum((1,3)).mean(1))
write('diagnostic',rows)
