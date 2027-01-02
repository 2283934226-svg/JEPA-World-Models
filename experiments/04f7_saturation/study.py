from pathlib import Path
import numpy as np,csv
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN']
seeds=[2701,2702,2703]
n=3200; N=6*n
ids=np.arange(N);group=ids//6
d=dict(np.load('pool.npz'));L=d['limits'][1:4];level=L[ids//2%3]
assert list(L)==[128,152,180] and not d['active'][:,-1].any()
gap=lambda y:np.abs(y[...,0]-y[...,1])
truth=gap(d['y'])
G=truth[:,1:4].reshape(N,10)
unlim=np.broadcast_to(truth[:,4:5],(n,3,2,10)).reshape(N,10)
F=d['f'][group];first=d['first'][:,1:4].reshape(N,10,2)
active=first.any(-1);hit=active[:,8]
assert np.array_equal(active,d['active'][:,1:4].reshape(N,10))
np.testing.assert_allclose(G[~active],unlim[~active],rtol=0,atol=1e-7)
delta=G[:,8]-G[:,7];wide=unlim[:,8]-unlim[:,7]
reg=G.max(1,keepdims=True)-G
optimal=reg<1e-8
best5=optimal[:,8];low5=(G>G[:,[8]]+1e-8).sum(1)>=2
base=truth[:,0]
flip=~((base.max(-1,keepdims=True)-base<1e-8)[:,None].reshape(n,1,2,10)&optimal.reshape(n,3,2,10)).any(-1).ravel()
C=active.any(1)*2+flip
cells=[(level==l)&(C==c) for l in L for c in [0,1,3]]
groups=lambda z:np.unique(group[z]).size
assert min(map(groups,cells))>=40
wt=sum(z/z.sum() for z in cells)/9
assert abs(wt.sum()-1)<1e-10
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def table(name):return list(csv.DictReader(open(name+'.csv')))
def pred(m,s):
    return gap(np.load(f'pred/{m}_{s}.npy',mmap_mode='r')).reshape(N,8,10)
def tag(v,t):return np.where(v>t,2,np.where(v< -t,0,1))
labels=['reversal','plateau','growth']
main=hit&(wide>.1)
zones={'all':np.ones(N,bool),'contact':hit,'free':~hit,'new':hit&~active[:,7],
       'both':hit&active[:,7],'wide_growth':main,'optimal5':best5,'contact_optimal5':hit&best5,
       'low5_contact':hit&low5,'CR':wt>0}
for l in L:
    zones[f'limit{l}']=level==l
    zones[f'hit{l}']=hit&(level==l)
for k,desc in enumerate(labels):zones[desc]=main&(tag(delta,.1)==k)
def physics():
    rows=[]
    for zone,mask in zones.items():
        if not mask.any():continue
        w=wt if zone=='CR' else mask/mask.sum()
        row=dict(zone=zone,count=mask.sum(),groups=groups(mask),contacts=w@hit,
            gap5=w@G[:,8],delta=w@delta,wide_delta=w@wide,optimal5=w@best5,
            **{key:w@(tag(delta,.1)==k) for k,key in enumerate(labels)})
        rows.append(row)
    save('physics',rows)
def metrics(P):
    choose=np.where(P==P.max(-1,keepdims=True),F[:,None,:],np.inf).argmin(-1)
    loss=reg[ids[:,None],choose];pick=choose==8
    err=P-G[:,None,:]
    step=P[:,:,8]-P[:,:,7];bias=step-delta[:,None]
    idx=hit[:,None]&low5[:,None]&pick
    assert np.isfinite(err).all() and np.allclose(bias,err[:,:,8]-err[:,:,7])
    v=dict(e5=err[:,:,8],e45=err[:,:,7],mae5=abs(err[:,:,8]),over5=err[:,:,8]>0,
           step=step,B=bias,absB=abs(bias),overB=bias>0,step45_error=err[:,:,7]-err[:,:,6],
           pick5=pick,loss=loss,correct=loss<1e-8,event=idx,event_L=idx*loss,
           growth=step>.1,plateau=abs(step)<=.1,reversal=step<-.1)
    return np.stack([a.mean(1) for a in v.values()],axis=1),list(v),choose,step
def run():
    physics()
    summary=[];force=[];conf=[];values=[];picks=[]
    for m in models:
        vals=[];dec=[];ds=[];errs=[]
        for s in seeds:
            P=pred(m,s);V,cols,ch,step=metrics(P)
            vals.append(V);dec.append(ch);ds.append(step)
            err=P[:,:,:9]-G[:,None,:9]
            errs.append(np.stack([err.mean(1),abs(err).mean(1),(err>0).mean(1)],-1))
        X=np.stack(vals);values.append(X);picks.append(dec)
        for zone,z in zones.items():
            if not z.any():continue
            w=wt if zone=='CR' else z/z.sum()
            v=np.einsum('snk,n->sk',X,w)
            for s,r in zip([*seeds,'avg'],[*v,v.mean(0)]):
                sub=dict(zip(cols,r))
                summary.append(dict(model=m,zone=zone,seed=s,**sub,
                    share=sub['event_L']/sub['loss'] if sub['loss'] else '',
                    miss5=1-sub['pick5'] if 'optimal5' in zone else '',
                    miss_cost=sub['loss']/(1-sub['pick5']) if 'optimal5' in zone and sub['pick5']<1 else ''))
        E=np.mean(errs,0)
        for k in range(9):
            for part,mask in [('all',zones['all']),('contact',active[:,k]),('free',~active[:,k]),('5Ncontact',hit)]:
                if not mask.any():continue
                b,mae,over=E[mask,k].mean(0)
                g=G[mask,k].mean()
                force.append(dict(model=m,force=F[0,k],zone=part,count=mask.sum(),groups=groups(mask),actual=g,predicted=b+g,bias=b,mae=mae,over=over))
        for t in [.05,.1,.2]:
            true=tag(delta,t);h=tag(np.stack(ds),t)
            for zone,z in [('all',hit),('new',hit&~active[:,7]),('both',hit&active[:,7])]:
                for k,name in enumerate(labels):
                    sub=z&(wide>t)&(true==k)
                    if not sub.any():continue
                    prob=np.stack([(h[:,sub]==j).mean((1,2)) for j in range(3)],-1)
                    for s,v in zip([*seeds,'avg'],[*prob,prob.mean(0)]):
                        conf.append(dict(model=m,seed=s,threshold=t,zone=zone,actual=name,count=sub.sum(),groups=groups(sub),**dict(zip(labels,v))))
        print(m,'OK',flush=True)
    save('scores',summary);save('forces',force);save('confusion',conf)
    save('summary',[r for r in summary if r['seed']=='avg'])
    balanced=[]
    for m in models:
        for t in [.05,.1,.2]:
            rr=[r for r in conf if r['model']==m and r['seed']=='avg' and r['zone']=='all' and r['threshold']==t]
            assert len(rr)==3
            balanced.append(dict(model=m,threshold=t,balanced_accuracy=np.mean([r[r['actual']] for r in rr]),
              accuracy=sum(r['count']*r[r['actual']] for r in rr)/sum(r['count'] for r in rr),**{r['actual']:r[r['actual']] for r in rr}))
    save('recognition',balanced)
    np.savez_compressed('decisions.npz',models=models,seeds=seeds,choice=np.array(picks,dtype=np.uint8),CR=wt)
    np.savez_compressed('metrics.npz',X=np.array(values),cols=cols)
if __name__=='__main__':run()
