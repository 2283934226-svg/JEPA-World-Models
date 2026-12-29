from fit import *
for group in ['extra','top']:
 ds=[json.load(open(p)) for p in sorted(Path(group).glob('*.json'))]
 assert len(ds)==24
 x=T([r['x'] for d in ds for r in d['rows']])[:,None].repeat(1,2,1)
 y=np.array([[target(r) for r in d['rows']] for d in ds])
 pred={'actual':y}
 for kind in ['JEPA','MLP']:
    ps=[]
    for s in range(2701,2704):
        arr=[]
        for i,d in enumerate(ds):
            net=Net()
            state,mu,sd=t.load(f'{kind}{s}_{d["id"]//3%4}.pt',weights_only=True)
            net.load_state_dict(state)
            with t.no_grad():
                log=net(x[i*6:i*6+6],a[:6],h[:6])[0]
                arr.append(t.cat([log[:,:3].sigmoid(),mu+sd*log[:,3:]],1).numpy())
        ps.append(arr)
    pred[kind]=np.mean(ps,axis=0)
 with open(group+'.csv','w') as f:
    w=csv.writer(f);w.writerow(['case','action','model',*names])
    for m,p in pred.items():
        for i,d in enumerate(ds):
            for j in range(6):w.writerow([d['id'],j,m,*p[i,j]])
 print(group,y[:,:,:3].sum(0))
 for k,j in [(4,2),(3,1),(5,5)]:
    b=y[:,j,k]-y[:,0,k];print(names[k],np.isfinite(b).sum(),(b>.1).sum(),(b<-.1).sum(),np.nanmean(b),np.nanmean(y[:,0,k]),[np.nanmean(p[:,j,k]-p[:,0,k]) for p in pred.values()])
