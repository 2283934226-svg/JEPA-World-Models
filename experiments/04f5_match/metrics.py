from score import *
i,j=np.triu_indices(10,1)
def metric(m):
    rows=[]
    for s in seeds:
        y=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        for l,lim in enumerate(levels[1:]):
            v=d['y'][:,l+1];act=d['active'][:,l+1]
            tru=(v[...,j,:]-v[...,i,:])[:,:,None]
            norm=np.linalg.norm(tru,axis=-1)
            mask=norm>1e-8
            delta=np.take(y[:,l],j,axis=-2)-np.take(y[:,l],i,axis=-2)
            p=np.linalg.norm(delta,axis=-1)
            assert p.shape==(N,2,8,45)
            ratio=p/np.where(mask,norm,1.)
            cos=(delta*tru).sum(-1)/(norm*p+1e-12)
            active=(act[...,i]|act[...,j])[:,:,None]
            for part,valid in [('all',mask),('active',mask&active)]:
                valid=np.broadcast_to(valid,ratio.shape)
                W=np.stack([np.broadcast_to(a[k][:,l,:,None,None],ratio.shape)[valid] for k in methods])
                W/=W.sum(1,keepdims=True)
                result={}
                for key,val in [('mag',ratio),('cos',cos),('abs_err',abs(ratio-1))]:
                    r=val[valid];order=np.argsort(r)
                    result[key+'_mean']=W@r
                    result[key+'_median']=[r[order[np.searchsorted(np.cumsum(w[order]),.5)]] for w in W]
                for k,name in enumerate(methods):
                    rows.append(dict(method=name,limit=lim,model=m,seed=s,part=part,n_pairs=int(valid.sum()//8),excluded=int((~mask & (active if part=='active' else True)).sum()),**{key:v[k] for key,v in result.items()}))
        print(m,s,flush=True)
    return rows
if __name__=='__main__':
    publish('model',dict(text='主比较损失（mm）   MLP 0.866   /   MLP-JEPA 0.902   /   GRU 0.881   /   GRU-JEPA 0.913   /   10NN 1.080'))
    Path('live/phase').write_text('配对重采样完成    ·    正在计算 45 对动作的幅度与方向')
    with Pool(4) as pool:rows=sum(pool.map(metric,models[:-1]),[])
    write('action_seeds',rows)
    out=[]
    for method in methods:
        for m in models[:-1]:
            for part in ['all','active']:
                for lim in levels[1:]+['avg']:
                    sub=[r for r in rows if r['method']==method and r['model']==m and r['part']==part and (lim=='avg' or r['limit']==lim)]
                    out.append(dict(method=method,limit=lim,model=m,part=part,**{k:np.mean([r[k] for r in sub]) for k in sub[0] if k.endswith(('_mean','_median'))}))
    write('actions',out)
    Path('live/phase').write_text('统计已完成    ·    核验独立复算与交互回放')
