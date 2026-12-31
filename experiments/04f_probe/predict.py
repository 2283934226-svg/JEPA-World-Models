"""Prediction process reads no held-out branch labels. Output axes group, world,
noise, condition (HPMN), candidate in original order, two slider displacements."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import torch as t
from models import SEEDS,MODELS,Net,features

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def nearest(obs,z):
    train=dict(np.load('train/obs.npz'))
    targets=np.load('train/truth.npz')['y'][:,:,:,-1].reshape(-1,10,2)
    noise=features(train,'train',1,36)
    pred=np.empty((*z.shape[:-1],10,2),dtype=np.float32)
    def design(d,feat):
        h=np.repeat(d['x'].reshape(len(feat),1,16),2*feat.shape[2],axis=1)
        return np.c_[h.reshape(-1,16),feat.reshape(-1,8)]
    for c in range(4):
        X=design(train,noise[...,c,:])
        mu=X.mean(0)
        sd=X.std(0)
        sd[sd<1e-10]=1.
        X=(X-mu)/sd
        Y=(design(obs,z[...,c,:])-mu)/sd
        rows=[]
        for i in range(0,len(Y),512):
            y=Y[i:i+512]
            dist=(y*y).sum(1,keepdims=True)+(X*X).sum(1)-2*y@X.T
            idx=dist.argsort(axis=1,kind='stable')[:,:10]
            rows.append(targets[idx].mean(1))
        pred[:,:,:,c]=np.concatenate(rows).reshape(len(z),2,8,10,2)
    return pred

@t.no_grad()
def infer(model,s,obs,z,perm):
    net=Net(model)
    net.load_state_dict(t.load(f'weights/{model}_{s}.pt',map_location='cpu',weights_only=True))
    net.double().eval()
    encoded=net.encode(t.from_numpy(obs['x']))
    out=[]
    for i in range(0,len(z),32):
        sl=slice(i,i+32)
        size=len(z[sl])
        force=np.take_along_axis(obs['f'][sl],perm[sl],axis=1)
        e=encoded[sl,None,None,:].expand(-1,64,10,-1)
        a=t.from_numpy(force-3)[:,None,:,None].expand(-1,64,-1,-1)
        v=t.from_numpy(z[sl]).double().reshape(size,64,1,8).expand(-1,-1,10,-1)
        pred=20*net.head(net.dyn(t.cat((e,a,v),3))).numpy()
        pred=np.take_along_axis(pred,perm[sl].argsort(1)[:,None,:,None],axis=2)
        out.append(pred.reshape(size,2,8,4,10,2))
    return np.concatenate(out)

def predict(split):
    assert split in ('dev','test')
    root=Path(split)
    if split=='test':
        from lock import validate
        validate()
        assert not (root/'pred').exists()
    obs=dict(np.load(root/'obs.npz'))
    z=features(obs,split,8)
    perm=np.random.default_rng(42140).random((len(z),10)).argsort(1)
    folder=root/'pred'
    folder.mkdir(exist_ok=True)
    manifest={}
    def save(name,y):
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(y[:,0,:,2:],y[:,1,:,2:])
        path=folder/(name+'.npy')
        np.save(path,y)
        manifest[name]=sha(path)
    save('10NN',nearest(obs,z))
    for kind in MODELS:
        for seed in SEEDS:
            y=infer(kind,seed,obs,z,perm)
            # Recheck every candidate and decision under standard ordering.
            other=infer(kind,seed,obs,z,np.tile(np.arange(10),(len(z),1)))
            np.testing.assert_allclose(y,other,rtol=0,atol=1e-10)
            np.testing.assert_array_equal(abs(y[...,0]-y[...,1]).argmax(-1),abs(other[...,0]-other[...,1]).argmax(-1))
            np.testing.assert_allclose(y[:,0,:,2:],y[:,1,:,2:],atol=1e-10,rtol=0)
            y=y.astype(np.float32)
            np.testing.assert_array_equal(y,other.astype(np.float32))
            save(f'{kind}_{seed}',y)
            print(kind,seed,'checked',flush=True)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
    predict(sys.argv[1])
