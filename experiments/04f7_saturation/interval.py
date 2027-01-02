from study import *
db=np.load('metrics.npz')
X=db['X'];cols=list(db['cols']);avg=X.mean(1)
info=[]
for zone,terms in [
    ('contact',['B','overB','e5','over5','step','mae5','step45_error']),
    ('all',['B','e5','over5','loss','event','event_L']),
    ('free',['B','e5']),('optimal5',['loss','pick5']),('contact_optimal5',['loss','pick5']),
    ('new',['B','e5']),('both',['B','e5']),('reversal',['reversal','growth','B']),
    ('plateau',['plateau','growth','B']),('growth',['growth','B']),
    ('hit128',['B']),('hit152',['B']),('hit180',['B'])]:
    info.append((zone,terms))
parts=[];sizes={}
for zone,terms in info:
    mask=zones[zone]
    mat=avg[:,:, [cols.index(k) for k in terms]].transpose(1,0,2).reshape(N,-1)
    mat=np.column_stack([np.ones(N),mat])*mask[:,None]
    parts.append(mat.reshape(n,6,-1).sum(1))
    sizes[zone]=mat.shape[1]
small=[cols.index(k) for k in ['event','event_L','loss']]
q=avg[:,:,small].transpose(1,0,2).reshape(N,-1)
for mask in cells:
    parts.append((np.column_stack([np.ones(N),q])*mask[:,None]).reshape(n,6,-1).sum(1))
ALL=np.concatenate(parts,1)
def stats(samples):
    start=0;out={}
    for zone,terms in info:
        block=samples[:,start:start+sizes[zone]];start+=sizes[zone]
        assert (block[:,0]>0).all()
        arr=(block[:,1:]/block[:,[0]]).reshape(len(samples),5,-1)
        for j,k in enumerate(terms):out[(zone,k)]=arr[:,:,j]
    cr=samples[:,start:].reshape(len(samples),9,-1)
    assert (cr[:,:,0]>0).all()
    v=(cr[:,:,1:]/cr[:,:,[0]]).mean(1).reshape(len(samples),5,3)
    for j,k in enumerate(['event','event_L','loss']):out['CR',k]=v[:,:,j]
    for zone in ['all','CR']:
        out[zone,'share']=out[zone,'event_L']/out[zone,'loss']
    for zone in ['optimal5','contact_optimal5']:
        out[zone,'miss5']=1-out[zone,'pick5']
        out[zone,'miss_cost']=out[zone,'loss']/out[zone,'miss5']
    return out
def contrasts(x):
    return np.column_stack((x,x[:,1]-x[:,0],x[:,3]-x[:,2]))
if __name__=='__main__':
    rng=np.random.default_rng(42740)
    ref=stats(ALL.sum(0,keepdims=True))
    batches=[]
    for i in range(20):
        W=rng.multinomial(n,np.full(n,1/n),size=500).astype(float)
        batches.append(stats(W@ALL))
    vals={(r['zone'],r['model'],r['seed']):r for r in table('scores')}
    out=[]
    for (zone,k),base in ref.items():
        boot=contrasts(np.concatenate([b[zone,k] for b in batches]))
        lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
        actual=contrasts(base)[0]
        pred=contrasts(np.array([[float(vals[zone,m,s][k]) for m in models] for s in [*map(str,seeds),'avg']]))
        np.testing.assert_allclose(actual,pred[-1],atol=1e-10)
        for j,name in enumerate(models+['MLP-JEPA minus MLP','GRU-JEPA minus GRU']):
            out.append(dict(zone=zone,metric=k,model=name,mean=actual[j],lo=lo[j],hi=hi[j],**dict(zip(map(str,seeds),pred[:3,j]))))
    save('effects',out)
    print('10,000 paired draws checked')
