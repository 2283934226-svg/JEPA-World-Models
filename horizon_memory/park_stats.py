import csv,numpy as np
from analysis import save
out=[]
for s in ['new','old']:
 a=list(csv.DictReader(open('parked_'+s+'.csv')))
 for k in sorted(set((x['pose'],x['shape']) for x in a)):
    b=[x for x in a if (x['pose'],x['shape'])==k]
    assert len(b)==9
    row=dict(split=s,pose=k[0],shape=k[1],N=len(b),above1=sum(float(x['max740'])>=1 for x in b),above5=sum(float(x['max740'])>=5 for x in b),peak740=round(max(float(x['max740']) for x in b),4),median740=round(np.median([float(x['max740']) for x in b]),4),rot740=round(np.median([float(x['deg740']) for x in b]),3),above5_long=sum(float(x['max1250'])>=5 for x in b))
    out.append(row);print(*row.values())
save('stability',out)
