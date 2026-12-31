"""Post hoc: first discordant pair in dataset order and limit-crossing counts."""
from common import *
from evaluate import save
d=np.load(BASE/'dev/raw.npz')['pos'].reshape(200,2,2,-1)[...,280:].reshape(200,2,2,10,160)
r=abs(d[:,:,0,:,-1]-d[:,:,1,:,-1])
np.testing.assert_allclose(r,abs(np.diff(truth('dev')[:,:,:,-1],axis=-1)[...,0]),atol=1e-10,rtol=0)
conflict=~((r.max(-1,keepdims=True)-r<=1e-8).all(1).any(-1))
cross=d.max((1,2,3,4))>118
print('any candidate exceeded nominal upper limit',[(int(cross[k].sum()),int(k.sum())) for k in (conflict,~conflict)])
i=np.flatnonzero(conflict)[0]
scores={'true_mm':r[i]}
for model in (*MODELS,'10NN'):
    y=np.load(f'pred/{model}_std_2701.npy')[i,:,0,1].astype(float)
    scores[model+'_mm']=abs(y[...,0]-y[...,1])
save('case.csv',[dict(group=i,world='AB'[w],force_N=f,max_position_mm=d[i,w,:,j].max(),
                       **{k:v[w,j] for k,v in scores.items()})
                  for w in range(2) for j,f in enumerate(data('dev')['f'][i])])
