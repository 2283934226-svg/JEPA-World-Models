from ranking import *
# Select the first eligible occurrence for each GRU-JEPA outcome in each region.
payload=[];rows=[]
for j,s in enumerate(seeds):
    P=np.stack([gap(pred(m,s)) for m in models])
    b=P[3];best=choose(b,F[:,None])
    win=b[ids,:,u]>b[ids,:,v]
    for zone in ('active','near','far'):
        for tag,cond in zip(['win','A','B','C'],[best==u[:,None],best==v[:,None],(~win)&(best!=v[:,None]),win&(best!=u[:,None])]):
            t,h=np.argwhere(cond&masks[zone][:,None]&(weights['CR'][:,None]>0))[0]
            meta=dict(seed=s,group=int(grp[t]),world='AB'[world[t]],limit=int(lim[t]),draw=int(h)+1,zone=zone,case=tag)
            payload.append(dict(**meta,f=F[t].tolist(),truth=g[t].tolist(),hit=hit[t].tolist(),scores=P[:,t,h].tolist()))
            for r in order[t]:
                rows.append(dict(**meta,force=F[t,r],active=int(hit[t,r]),truth=g[t,r],**dict(zip(models,P[:,t,h,r]))))
save('examples',rows)
Path('explore.html').write_text(Path('template.html').read_text().replace('DATA_HERE',json.dumps(dict(models=models,data=payload))))
