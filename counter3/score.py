import csv,numpy as np
d=dict(np.load('results.npz'));names=d.pop('names');y=d.pop('actual')
for m in ['JEPA','MLP','oldJEPA','oldMLP']:d[m]=np.mean([d[m+str(s)] for s in range(2701,2704)],axis=0)
d['zero']=np.zeros_like(y)
print('success stable risk and paired gains/losses')
for j in range(6):
 z=y[:,j,1]-y[:,0,1]
 print(j,y[:,j,:3].sum(0),sum(z>0),sum(z<0))
with open('effects.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','action','variable','pairs','actual_delta','pred_delta','MAE_delta','RMSE_delta','direction_n','correct','corr'])
 for m,p in d.items():
    for j in [1,2,3,4,5,0]:
        a=[j] if j else list(range(1,6))
        for k,name in enumerate(names):
            v=(y[:,a,k]-y[:,[0],k]).flatten();u=(p[:,a,k]-p[:,[0],k]).flatten()
            b=np.isfinite(v+u)
            if not b.any():continue
            v,u=v[b],u[b]
            t=np.abs(v)>[0,0,0,.1,.1,.1,.5,.5][k]
            row=[m,j or 'all',name,len(v),v.mean(),u.mean(),abs(v-u).mean(),np.mean((v-u)**2)**.5,t.sum(),(v[t]*u[t]>0).sum(),np.corrcoef(v,u)[0,1] if min(v.std(),u.std())>1e-9 else None]
            w.writerow(row)
            if m=='JEPA' and (j,k) in [(1,3),(2,4),(3,6),(5,5)]:
                print(name,len(v),sum(v>.1),sum(v<-.1),np.round([v.mean(),np.median(v),u.mean()],3))
with open('selection.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','success','capsule','ellipsoid','risk','counts'])
 for m,p in d.items():
    if m.startswith('old'):continue
    act=p[:,:,1].argmax(1)
    r=y[np.arange(len(y)),act]
    row=[m,r[:,1].sum(),r[72:,1].sum(),r[:72,1].sum(),r[:,2].sum(),np.bincount(act,minlength=6)]
    print(*row);w.writerow(row)
 print('oracle',y[:,:,1].max(1).sum())
