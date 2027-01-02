"""Cross-check raw physics, paired scoring and confidence interval without events.py functions."""
import numpy as np, json
from score import read,write
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('previous','../04f11_transfer/generate.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
x=np.load('pool.npz');p=np.load('pred/paths.npy',mmap_mode='r')
T=x['first'][:,1:4]
cross=p[...,:-1]>x['limits'][None,1:4,None,None,None,None]
np.testing.assert_array_equal(np.where(cross.any(-1),cross.argmax(-1)+2,0),T)
np.testing.assert_allclose(p[...,-1]-p[...,-2],x['velocity'][:,1:4],rtol=0,atol=1e-11)
print('153,600 block trajectories: first active step and terminal velocity verified')
params=prev.parameters
prev.parameters=lambda old_seed,idx:params(43210,idx)  # 4F-11 hardcodes its old key
samples=json.loads(Path('live/samples.json').read_text())
for r in samples:
    g=r['g'];l=r['j']-1
    _,check=prev.group(g,True)
    np.testing.assert_allclose(check[1:4].transpose(0,1,3,2,4),p[g],rtol=0,atol=1e-9)
    np.testing.assert_allclose(np.array(r['pos'])[...,1:],p[g,l],rtol=0,atol=1e-8)
print('6 replay cases match previous simulator with reversed action checks')
gaps=np.abs(p[...,1,:]-p[...,0,:])
diff=gaps[...,1,:]-gaps[...,0,:]
records=[]
for i,j,w in np.argwhere(diff[...,-1]<-.1):
    if diff[i,j,1-w,-1]<=.1 or (T[i,j,:,1,0]>0).sum()!=1:continue
    d=diff[i,j,w];h=T[i,j,w,1,0]
    assert h>0
    t=160
    while t>1 and d[t-2]<-.1:t-=1
    assert max(d[:t-1])>.1
    records.append((i,j,w,h,t))
rows=read('cases')
assert len(rows)==len(records)
for r,(i,j,w,h,t) in zip(rows,records):
    assert (int(r['group'])-1,int(r['limit']),r['side'],int(r['T_ms']),int(r['tau_ms']))==(i,[128,152,180][j],'AB'[w],h,t)
i,j,w,h,t=np.array(records).T
quick=(t-h>=0)&(t-h<=10)
sums=np.zeros((6400,2))
for s in (2701,2702,2703):
    y=np.load(f'pred/GRU-JEPA_{s}.npy',mmap_mode='r')[i,j,w]
    m=(np.abs(y[:,:,1,0]-y[:,:,1,1])>np.abs(y[:,:,0,0]-y[:,:,0,1])+1e-7).sum(1)
    np.testing.assert_array_equal(m,[int(r[f'GRU-JEPA_{s}_wrong_of8']) for r in rows])
    np.add.at(sums[:,0],i,m*quick);np.add.at(sums[:,1],i,m)
    print(s,int(m[quick].sum()),int(m.sum()),m[quick].sum()/m.sum())
def main(r):return r['model']=='GRU-JEPA' and r['zone']=='wrong' and r['metric']=='within10'
primary=next(r for r in read('effects') if main(r))
rng=np.random.default_rng(43240)
out=np.empty((10000,2))
for b in range(0,len(out),100):
    out[b:b+100]=rng.multinomial(6400,np.ones(6400)/6400,size=100)@sums
a,b=sums.sum(0)
np.testing.assert_allclose([a/b,*np.percentile(out[:,0]/out[:,1],[2.5,97.5])],[float(primary[k]) for k in ('mean','lo','hi')],rtol=0,atol=1e-13)
print('bootstrap verified',int(a),int(b),a/b)
extra=[]
for name,mask in [('0-10',quick),('>10',~quick)]:
    extra.append(dict(window_ms=name,pairs=mask.sum(),mean_abs_delta_mm=abs(diff[i,j,w,-1][mask]).mean(),
           mean_T_ms=h[mask].mean(),also_hit_4_5N=(T[i,j,w,0,0][mask]>0).mean()))
write('exploratory',extra)
print('PASS')
