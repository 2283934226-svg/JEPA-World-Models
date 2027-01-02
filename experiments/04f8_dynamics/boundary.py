"""Post hoc physical diagnostic only. Never change or persist corrected model predictions."""
from analysis8 import *
cap=level-d['origin'][group]
zones.update(post_still=main&still[:,:,0].all(1),post_not_both_still=main&~still[:,:,0].all(1))
rows=[]
for m in ['MuJoCo']+models:
    for s in (['actual'] if m=='MuJoCo' else seeds):
        P=y[:,None] if m=='MuJoCo' else predict(m,s)
        excess=P-cap[:,None,None,None]
        # Separate contributions from motion above the limit and motion up to it.
        above=np.maximum(excess[...,0],0)
        below=np.minimum(excess[...,0],0)
        np.testing.assert_allclose(diff(above)+diff(below),diff(P[...,0]),atol=1e-10)
        for zone,z in zones.items():
            if not z.any():continue
            out=dict(model=m,seed=s,zone=zone,**counts(z),light_gain=diff(P[z,...,0]).mean(),
                above_gain=diff(above[z]).mean(),below_gain=diff(below[z]).mean(),
                heavy_gain=diff(P[z,...,1]).mean())
            for j,f in enumerate(['45','5']):
                x=excess[z,:,j,0]
                for k,v in [('mean',x),('above1',x>1),('below1',x< -1),('above2',x>2),('below2',x< -2),('within1',abs(x)<=1)]:
                    out['f'+f+'_'+k]=v.mean()
            rows.append(out)
save('boundary',rows)
out=[]
for zone in ['single','late','middle','post_still','tight','loose','double','free']:
    for m in ['MuJoCo']+models:
        rr=[r for r in rows if r['model']==m and r['zone']==zone]
        if not rr:continue
        out.append(dict(model=m,zone=zone,**{k:np.mean([r[k] for r in rr]) for k in list(rr[0])[5:]}))
save('boundary_mean',out)
