"""Independent paired scoring and post-hoc ranking on the conflict subset."""
from common import *
from infer import measurements,neural
import csv
from evaluate import save
dv=data('dev')
raw=np.load(BASE/'dev/raw.npz')['pos']
positions=raw.reshape(200,2,2,-1)[:,:,:,439::160]
gap=abs(positions[:,:,0]-positions[:,:,1])
assert np.allclose(gap,abs(truth('dev')[:,:,:,-1,0]-truth('dev')[:,:,:,-1,1]))
best=gap.argmax(-1)
R=gap.max(-1,keepdims=True)-gap
conflict=~np.any(np.all(R<=1e-8,axis=1),axis=1)
assert conflict.sum()==59
saved=np.load('paired.npz')
rows=[]
for m in (*MODELS,'10NN'):
 for arm in ('raw','std','legacy') if m=='10NN' else ('raw','std'):
    values=[]
    for si,s in enumerate(SEEDS):
        pred=np.load(f'pred/{m}_{arm}_{s}.npy').astype(float)
        if m!='10NN':
            # Literally replace P measurements by the other world's and run the frozen network.
            z=measurements(s)
            z[:,:,:,1,:6]=z[:,::-1,:,1,:6].copy()
            if arm=='std':
                z=scale(z,np.load('stats.npy'))
            net=Net(m)
            path=BASE/'weights' if arm=='raw' else Path('weights')
            net.load_state_dict(t.load(path/f'{m}_{s}.pt',weights_only=True))
            p=neural(net.double().eval(),dv['x'],z.reshape(-1,8),dv['f'])[0]
            np.testing.assert_array_equal(p.reshape(pred.shape)[:,:,:,1],pred[:,::-1,:,1])
        score=abs(pred[:,:,:,1,:,0]-pred[:,:,:,1,:,1])
        j=score.argmax(-1)
        chosen=np.take_along_axis(gap[:,:,None,:],j[...,None],-1)[...,0]
        swapped=np.take_along_axis(gap[:,:,None,:],j[:,::-1,...,None],-1)[...,0]
        u=(chosen-swapped).mean((1,2))
        np.testing.assert_allclose(saved[m+'_'+arm+'_U'][si],u,atol=1e-10)
        # Correct contrast: preferring A's optimum vs B's should increase when going B -> A.
        I=np.arange(len(gap))[:,None]
        a=score[I,np.arange(2)[None,:],:,best[:,0,None]]
        b=score[I,np.arange(2)[None,:],:,best[:,1,None]]
        v=(a-b)[:,0]-(a-b)[:,1]
        change=j[:,0]!=j[:,1]
        d=np.stack([u,change.mean(-1),((v>1e-8)+.5*(abs(v)<=1e-8)).mean(1),
                    (v).mean(1),((chosen-swapped)>1e-8).mean((1,2)),
                    ((chosen-swapped)<-1e-8).mean((1,2))],-1)
        values.append(d)
    arr=np.mean(values,0)
    for label,mask in [('all',np.ones(len(gap),bool)),('conflict',conflict),('shared',~conflict)]:
        q=arr[mask]
        leave=(q[:,0].sum()-q[:,0])/(len(q)-1)
        rows.append(dict(model=m,arm=arm,group=label,n=len(q),U=q[:,0].mean(),
                   swap_rate=q[:,1].mean(),direction=q[:,2].mean() if label=='conflict' else '',
                   margin_shift=q[:,3].mean() if label=='conflict' else '',
                   helpful=q[:,4].mean(),harmful=q[:,5].mean(),loo_min=leave.min(),loo_max=leave.max()))
save('rank_check.csv',rows)
print('all 33 saved estimators matched on paired utility; 24 neural swaps identical')
