import numpy as np,json
from pathlib import Path
read=lambda k:json.loads(Path('live/'+k+'.json').read_text())
cases=read('samples');a=read('answers')
d=np.load('pool.npz')
for m in a:
    for si,s in enumerate([2701,2702,2703]):
        x=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')
        b=np.load(f'pred/ref_{m}_{s}.npy')
        for i,c in enumerate(cases):
            g,j=c['g'],c['j'];u=x[g,j-1];y=d['y'][g,j]
            ref=np.diff(abs(np.diff(b[g,j-1],axis=-1)[:,0]))[0]
            v=np.asarray(a[m][i][si])
            margin=lambda z: np.diff(abs(z[...,0]-z[...,1]),axis=-1)[...,0].T
            np.testing.assert_allclose(margin(u),v[...,0],atol=1e-10)
            extra=[margin(np.where(mask,y[:,None],u)) for mask in ([1,0],[0,1])]
            a[m][i][si]=np.concatenate([v,np.stack([*extra,v[...,0]-ref],-1)],-1).tolist()
p=Path('template.html').read_text().replace('__SAMPLES__',json.dumps(cases)).replace('__ANSWERS__',json.dumps(a))
Path('replay.html').write_text(p)
