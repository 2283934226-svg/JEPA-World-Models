from match import *
models=['MLP','MLP-JEPA','GRU','GRU-JEPA','10NN','5N']
seeds=[2701,2702,2703]
methods=['raw','CR','KR']
d=dict(np.load('pool.npz'));a=dict(np.load('match.npz'))
L=2*a['C']+a['R'];K=a['K']
labels=dict(raw=L*0,CR=L,KR=2*K+a['R'])
gap=lambda y:abs(y[...,0]-y[...,1])
g=gap(d['y'][:,1:]);reg=g.max(-1,keepdims=True)-g
def scoring():
    rows=[];cells=[];summary=[]
    loss=np.empty((6,3,N,3,2,8));choices=np.empty_like(loss,dtype=np.uint8)
    for i,m in enumerate(models):
        for j,s in enumerate(seeds):
            k=8
            if i<5:
                p=gap(np.load(f'pred/{m}_{s}.npy'))
                fs=d['f'][:,None,None,None,:]
                best=np.where(p==p.max(-1,keepdims=True),fs,np.inf).min(-1)
                k=(fs==best[...,None]).argmax(-1)
            choices[i,j]=k
            loss[i,j]=np.take_along_axis(reg,choices[i,j],axis=-1)
    assert np.isfinite(loss).all()
    np.savez_compressed('decisions.npz',models=models,seeds=seeds,choice=choices,loss=loss)
    hit=loss<1e-8
    for i,m in enumerate(models):
        v=loss[i].mean(-1);h=hit[i].mean(-1)
        for method in methods:
            w=a[method]
            for j,lim in enumerate(levels[1:]+['avg']):
                get=lambda x:(x*w).sum((1,3))[:,j] if j<3 else (x*w).sum((1,3)).mean(1)
                y,b=get(v),get(h)
                info=dict(method=method,limit=lim,model=m)
                for s,u,r in zip(seeds,y,b):rows.append(dict(**info,seed=s,L=u,hit=r))
                summary.append(dict(**info,L=y.mean(),hit=b.mean()))
        for kind,tag in [('CR',L),('K_cap2',K.clip(max=2)),('KR',labels['KR'])]:
            for j,lim in enumerate(levels[1:]):
                for k in np.unique(tag[:,j]):
                    mask=tag[:,j]==k
                    cells.append(dict(model=m,limit=lim,kind=kind,cell=k,n=mask.sum(),L=v[:, :,j][:,mask].mean(),hit=h[:,:,j][:,mask].mean()))
    write('seeds',rows);write('summary',summary);write('strata',cells)
    return loss.mean(-1)
def bootstrap(V):
    columns=[];groups={}
    for method in methods:
        groups[method]=[]
        for l in range(3):
            for k in a[method+'_cells']:
                mask=labels[method][:,l]==k
                value=(V.mean(1)[:,:,l]*mask).sum(-1).T
                groups[method].append(len(columns))
                columns.append(np.c_[mask.sum(1),value])
    X=np.stack(columns,1).reshape(N,-1)
    rng=np.random.default_rng(42540)
    batches=[]
    for b in range(20):
        W=rng.multinomial(N,np.full(N,1/N),size=500)
        z=(W@X).reshape(len(W),-1,7)
        assert z[:,:,0].min()>0
        batches.append(z[:,:,1:]/z[:,:,[0]])
        publish('model',dict(text=f'孪生组配对重采样   {500*(b+1):,} / 10,000    ·    每轮重新计算各格的均值'))
    B=np.concatenate(batches);rows=[]
    for method in methods:
        bs=B[:,groups[method]].reshape(len(B),3,-1,6).mean(2)
        means=(V*a[method]).sum((2,4))
        test=X.sum(0).reshape(-1,7)[groups[method]]
        np.testing.assert_allclose((test[:,1:]/test[:,[0]]).reshape(3,-1,6).mean(1),means.mean(1).T)
        for l,lim in enumerate(levels[1:]+['avg']):
            v=means[:,:,l] if l<3 else means.mean(-1)
            b=bs[:,l] if l<3 else bs.mean(1)
            for i,j in [(2,3),(0,1),(2,4),(3,4),(0,2)]+[(u,None) for u in range(6)]:
                diff=v[i]-(0 if j is None else v[j])
                lo,hi=np.percentile(b[:,i]-(0 if j is None else b[:,j]),[2.5,97.5])
                rows.append(dict(method=method,limit=lim,contrast=models[i]+(' minus '+models[j] if j is not None else ''),mean=diff.mean(),lo=lo,hi=hi,**dict(zip(map(str,seeds),diff))))
    write('effects',rows)
if __name__=='__main__':
    Path('live/phase').write_text('五种方法已完成    ·    正在核对配对区间及动作效应')
    bootstrap(scoring())
